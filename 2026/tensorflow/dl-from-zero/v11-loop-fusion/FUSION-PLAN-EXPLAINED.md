# plan、region、Step 与 XLA 融合：讨论笔记

整理日期：2026-10-22。对应本目录 [fusion.h](fusion.h) 的教学实现。

## 1. 先用一张图理解 region 和 Step

```cpp
a = x + bias;
b = a * scale;
c = square(b);
y = c + residual;
z = mean(y);       // 最终 fetch z
```

**region 是准备一起计算的原图节点集合。** 本例划分为：

```text
region ①：[Add(a), Mul(b), Square(c), Add(y)]
region ②：[Mean(z)]
```

第一个 region 的外部输入是 `x、bias、scale、residual`，输出是 `y`。
内部的 `a、b、c` 可以成为循环里的标量临时值，不必分配三份完整数组。
本版将 Mean 作为融合边界，因此它单独计算。

region 保存的是原来的 Node 指针，描述计算内容，不是数据缓冲区。
当前结构也允许只有一个节点的 region，并非所有 region 都会生成新 kernel。

**Step 是运行时执行计划中的一个执行单元。**

```cpp
struct Step {
    Node* output;                         // 产出哪个节点的值
    std::vector<Node*> region, inputs;     // 内部节点、外部输入
    std::shared_ptr<NativeKernel> kernel;  // 生成的融合 kernel，可以为空
};
```

| 执行单元 | region | inputs | output | 执行方式 |
|---|---|---|---|---|
| Step ① | Add、Mul、Square、Add | x、bias、scale、residual | y | 调用生成的融合 kernel |
| Step ② | Mean | y | z | 调用已有 tensor_mean |

region 描述“合在一起算什么”，Step 还包含“读什么、产出什么、调用哪个实现”。

不开融合时，每个计算节点分别成为一个 Step；开融合后，一个 Step 可以覆盖多个节点。
原图没有被删除或改写，变化发生在执行计划里。输入、常量和只读变量不创建计算 Step，
它们的值由 run 准备。

## 2. plan 为什么有两层递归？

两层递归分别解决“收集当前区域”和“安排区域之间的依赖”。

外层 `plan` 可以简化为：

```text
plan(root):
    如果已经规划过，返回
    如果是输入、常量或只读变量，返回

    collect(root)                  // 收集当前 region

    对 region 的每个外部输入:
        plan(input)                // 先安排它的生产步骤

    如果开启融合且 region 至少有两个节点:
        生成源码，查找代码缓存，必要时编译

    把当前 Step 追加到执行计划
```

里面的 `collect` 也递归：

```text
collect(node):
    如果已在当前 region，返回

    对 node 的每个输入 input:
        如果 input 可以吸收进当前 region:
            collect(input)
        否则:
            把 input 记为 region 的外部输入（去重）

    把 node 加入 region
```

- `collect` 沿输入边向上游扩展当前融合区域。
- `plan` 为区域外的依赖建立其他执行步骤。

它们是在遍历 DAG，并不是让用户的计算支持递归函数。构造 Session 时的 `visit`
还会检查环、形状、设备、算子元数，并统计消费边；环会被拒绝。

### 以 plan(z) 为例

```text
plan(z = Mean)
  collect(z)
    y 不能吸收进 Mean，记为外部输入
    当前 region = [Mean]

  plan(y)
    collect(y)
      向上吸收 Square、Mul、Add
      得到 region = [Add, Mul, Square, Add]
      外部输入 = [x, bias, scale, residual]

    plan(这些外部输入)
      都是输入或常量，不需要计算 Step

    编译融合 kernel
    追加 Step ①

  追加 Step ②
```

虽然从最终输出向上递归，但追加发生在递归返回之后，因此执行顺序自然是
“先生产输入，再消费输入”。这是 DFS 后序形成拓扑顺序的用法。

`collect` 同样先递归输入、再加入当前节点，所以 region 内也是拓扑顺序，
生成代码时不会先使用一个尚未定义的临时值。

这些递归只发生在建立 Session、编译计划时。每次 `run()` 顺序遍历 `steps_`，
不会重新递归规划。特别深的图仍可能遇到 C++ 调用栈限制；本版没有实现迭代式遍历。

## 3. 什么节点可以被吸收？

当前判定条件为：

```cpp
fuse
&& elementwise(root->type)
&& elementwise(input->type)
&& uses_[input] == 1
&& !fetched_.count(input)
```

含义是：

1. 开启融合。
2. 区域输出节点和待吸收节点都是支持的逐元素操作。
3. 待吸收节点只有一条消费边。
4. 用户没有要求单独返回该中间节点。

支持的逐元素操作为 `ADD、SUB、MUL、SQUARE、SIGMOID`。
形状兼容性已在前面的 visit 阶段检查：只支持同形状或 rank-0 标量广播。
当前整个 Session 都只支持 CPU；GPU 节点直接拒绝，不是自动划分后转交 GPU。

### 共享节点为什么是边界？

```text
          ┌→ b
a = x*x ──┤
          └→ c
```

本版先把 a 算成 Tensor，再交给下游，避免把它吸收进某一区域后另一处拿不到结果，
或不得不重复计算。

`uses_` 精确统计的是可达图中的消费边数，因此 `add(a, a)` 也计两次。
这是保守的教学规则，不代表共享节点在理论上绝对不能融合。

如果用户同时 fetch a 和最终结果，a 也必须保留可返回的完整输出。
Mean/ReduceSum 则作为本版的归约边界；不能直接把归约套入逐元素生成模板。
真实编译器可以有专门的归约融合实现。

### 三个去重集合分别做什么？

| 集合 | 范围 | 作用 |
|---|---|---|
| planned_ | 整个 Session 的规划过程 | 防止一个外部依赖重复建立 Step |
| members | 当前 region | 防止一个节点重复加入区域 |
| leaves | 当前 Step 的外部输入 | 防止同一外部输入重复占参数位置 |

## 4. 融合后到底执行什么？

`emit` 按 region 的拓扑顺序把每个操作写成标量表达式，组合成一个循环：

```cpp
for (size_t i = 0; i < n; ++i) {
    const float v0 = x[i] + bias[i];
    const float v1 = v0 * scale[0];
    const float v2 = v1 * v1;
    out[i] = v2 + residual[i];
}
```

这里的 v0/v1/v2 是标量局部值，编译器可以放入寄存器，不是三个中间 Tensor。
运行时只为该 Step 创建一个输出 Tensor，调用一次生成的原生入口。

本版没有预先手写 `FusedAddMulSquareAdd`。它分别知道 Add、Mul、Square 如何
变成标量表达式，再按图的连接关系组合，因此可以处理支持范围内的不同排列。

生成的完整源码作为 Session 内代码缓存的键；结构相同的区域可以复用机器码。
输入值改变不需要重新编译，缓存也不保存计算结果。

## 5. 真实 XLA 也生成代码，然后编译吗？

是这个方向，但通常不是生成 C++ 文件再启动 clang。

本 demo：

```text
自己的 Graph
  → 划分 region
  → 生成 C++ 单循环源码
  → 系统 C++ 编译器
  → 动态库中的机器码
```

XLA 的编译路径可以概括为：

```text
框架计算图
  → HLO 等编译器中间表示
  → 图优化、融合、布局等处理
  → 后端代码生成
  → 可执行机器码
```

CPU 后端可生成 LLVM IR，再交给 LLVM 生成原生代码；GPU 后端也有 LLVM、
TritonIR 等代码生成路径。“生成代码”中的代码可以是编译器 IR，
不一定是人平时编写的 .cpp 或 .cu 文件。

本 demo 展示这条编译链路的核心概念，没有复刻 XLA 的实际融合算法和完整后端。
我们的 region 可以帮助理解融合子图，但不是对真实 HLO fusion 数据结构的一比一复刻。

参考：[XLA 架构说明](https://openxla.org/xla/architecture)、
[XLA GPU 后端说明](https://openxla.org/xla/gpu_architecture)。

## 6. “匹配节点，替换成已有融合算子”也对吗？

对，这是另一种常见实现。TensorFlow 的 Grappler Remapper 会把常见子图替换成
优化过的融合 kernel。

| 路线 | 识别子图之后做什么 | kernel 来自哪里 |
|---|---|---|
| 模式匹配与替换 | 替换成已支持的融合操作 | 已有实现 |
| 编译式融合 | 将子图组合成编译单元，生成实现 | 编译器针对子图生成 |

前一种通常需要已有的融合实现支持该模式；后一种可以组合受支持的基本操作生成代码，
但仍然受合法性、后端能力与成本模型限制，不是任意图都能或都值得融合。

真实 XLA 也会混合使用这两条路线：一些计算生成代码，一些操作或组合会匹配到
优化库调用。不能把“模式匹配”和“代码生成”理解成互相排斥的系统。

参考：[TensorFlow Grappler 图优化](https://www.tensorflow.org/guide/graph_optimization)、
[XLA 编译流程中的库匹配与代码生成](https://openxla.org/xla/architecture)。

## 7. 本版代码阅读顺序

1. `FusionSession` 构造函数中的 `visit`：图验证、形状推导、消费边统计。
2. `plan` / `collect`：区域收集与步骤排序。
3. `emit`：由 region 生成标量表达式和循环。
4. `NativeKernel`：编译、加载机器码及资源释放。
5. `run`：准备输入，顺序执行 Step，返回 fetch。

性能数据、运行命令和支持边界见 [README](README.md)；
实际生成代码见 [连续逐元素循环](artifacts/affine_square_residual.generated.cpp)
和 [SwiGLU 循环](artifacts/swiglu.generated.cpp)。
