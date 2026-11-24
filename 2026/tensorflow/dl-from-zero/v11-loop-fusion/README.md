# v11 — 类 XLA 的逐元素图融合与代码生成

讨论笔记：[plan 的两层递归、region / Step 与 XLA 融合方式](FUSION-PLAN-EXPLAINED.md)。

这版在自己的教学框架里实现融合编译，复用 v9/v10 使用的 `lf::Graph`、
`Node`、`Tensor` 和逐元素算子。不依赖官方 TensorFlow，也不调用
`tf.function(jit_compile=True)`。

先从两个已有算子组合入手：

```cpp
// 连续逐元素：4 次遍历，3 个中间张量
auto y = g.add(g.square(g.mul(g.add(x, bias), scale)), residual);
// SwiGLU：3 次遍历，2 个中间张量
auto y = g.mul(g.mul(a, g.sigmoid(a)), b);
```

第一个选择平方而非 ReLU，是因为现有 Graph 已有 `SQUARE`，无需为例子扩展
历史版本的 op 枚举。`scale` 可以是标量，其余输入同形状。

## 如何使用

```cpp
#include "fusion.h"
lf::Graph g;
auto a = g.placeholder("a", {1024});
auto b = g.placeholder("b", {1024});
auto y = g.mul(g.mul(a, g.sigmoid(a)), b);

lf11::FusionSession plain(g, {y}, false); // 原 tensor_* kernel 分步执行
lf11::FusionSession fused(g, {y}, true);  // 建计划时生成并编译融合代码
lf11::Feeds feeds{{a, lf::Tensor(std::vector<int>{1024})},
                  {b, lf::Tensor(std::vector<int>{1024})}};
auto result = fused.run(feeds);
```

构建与复现（macOS/Linux，C++17 编译器，CMake ≥ 3.20）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
./build/fusion_demo bench artifacts
```

运行时仍需要构建时使用的 C++ 编译器。代码生成使用 `posix_spawn` 参数数组，
不经过 shell；每个原生 kernel 在私有临时目录编译，析构时卸载并清理。
编译失败直接报错，不把普通执行冒充 JIT 成功。

## 编译链路与阅读顺序

1. `fusion.h / FusionSession`：从 fetch 反向遍历 Graph，验证形状、设备、
   算子元数和 DAG，统计消费边。原图不被改写。
2. `plan`：贪心合并单消费者的逐元素生产者；在 fetch、共享生产者、
   归约处保留物化边界。执行计划中的多个 op 被一个融合 Step 替代。
3. `emit`：按区域拓扑序生成标量 SSA 临时变量和单个 `for` 循环；
   数组输入读取 `in[j][i]`，标量读取 `in[j][0]`。不是运行时逐元素解释 op。
4. `NativeKernel`：调用 C++ 编译器，以 `-O3 -ffp-contract=off` 编译动态库，
   经 `dlopen/dlsym` 获得机器码入口。没有启用 `fast-math`。
5. `run`：融合 Step 只分配一个输出 Tensor、调用一次原生入口。
   普通 Step 调用已有 `tensor_add/mul/square/sigmoid/...`。

例如自动生成的连续逐元素循环是：

```cpp
for (size_t i = 0; i < n; ++i) {
    const float v0 = x[i] + bias[i];
    const float v1 = v0 * scale[0];
    const float v2 = v1 * v1;
    out[i] = v2 + residual[i];
}
```

`v0/v1/v2` 是标量局部值，由编译器分配寄存器，不是三个中间 Tensor。
实际生成源码见 [连续逐元素](artifacts/affine_square_residual.generated.cpp) 和
[SwiGLU](artifacts/swiglu.generated.cpp)。

这对应 XLA 的核心思路：**图上的可融合区域 → 编译器内部表示 → 生成融合循环
→ 执行机器码**。这里标量 SSA 用 C++ 源码表示，机器码生成委托系统编译器，
没有实现完整的 HLO/LLVM 后端。官方概念参考：
[XLA 架构](https://openxla.org/xla/gpu_architecture)、
[Grappler 图优化](https://www.tensorflow.org/guide/graph_optimization)。
后者还说明了为什么不开 XLA 也可能有融合，因此不能把任何加速都归因于 XLA。

## 本机实测

2026-10-20，macOS 26.6.1 / arm64，AppleClang 17，单线程 CPU。
计时不依赖 TensorFlow，不包含输入创建；**包含每次 run 的计划执行、
输出分配及 fetch 拷贝**。每种模式热身 5 次，交替执行 21 次，报告中位数。
首次建计划和启动编译器的耗时单独记录，不混入热运行。

| 组合 | 元素数 | 分步 ms | 融合 ms | 分步 / 融合 |
|---|---:|---:|---:|---:|
| 加法→乘法→平方→残差 | 4,096 | 0.0290 | 0.0053 | 5.47× |
| 加法→乘法→平方→残差 | 262,144 | 0.9500 | 0.0962 | 9.87× |
| 加法→乘法→平方→残差 | 4,194,304 | 8.6433 | 0.8281 | 10.44× |
| SwiGLU | 4,096 | 0.0729 | 0.0455 | 1.60× |
| SwiGLU | 262,144 | 1.0431 | 0.4722 | 2.21× |
| SwiGLU | 4,194,304 | 10.8045 | 5.0912 | 2.12× |

原始数据见 [results.csv](artifacts/results.csv)。首次准备约 **507–948 ms**；
一次性调用通常不划算。每个 Session 内按完整生成源码缓存机器码，相同结构的
区域可共享入口，新的输入值不会触发编译；缓存不保存计算结果。

以 4,194,304 个元素为例：

| 组合 | op 执行次数 | op 输出累计逻辑字节数 |
|---|---:|---:|
| 连续逐元素 | 4 → 1 | 64 MiB → 16 MiB |
| SwiGLU | 3 → 1 | 48 MiB → 16 MiB |

这是 `run` 对 op 输出的计数，不是系统 allocator 调用次数、实测带宽或进程峰值
内存；不包含输入、容器元数据和最终 fetch 拷贝。分步路径保存中间输出到本次
run 结束。收益包含减少数组遍历、中间输出分配/初始化以及解释执行开销，
不能全部算成纯访存收益，也没有线程调度收益（本例单线程）。

**这些倍数只对本教学实现成立。** 分步基线是已有手写 `tensor_*` 循环，
不是专家手写的融合循环，也不是官方 TensorFlow/XLA 的性能基线。
SwiGLU 的 `exp` 计算仍然存在，因此减少访存并不意味着同样比例的加速。

## 正确性与边界

测试覆盖随机输入、空向量、1/7/257/65536 个元素、标量广播、纯标量、
变更 feed 值、多 fetch、共享子图、归约边界、代码复用、NaN/Inf，
以及缺失/错误 feed、形状不兼容、未知算子、GPU 设备的拒绝路径。
测试使用运行时检查，Release 模式不会因 `NDEBUG` 失效。

- 支持 `ADD/SUB/MUL/SQUARE/SIGMOID` 融合；单 op 保持原 kernel。
- `MEAN/REDUCE_SUM` 可执行但不进入融合区域。不会错误地把归约当逐元素操作。
- 只支持 FP32、静态同形状或 rank-0 标量广播；动态形状需新建 Session。
- Graph 必须比 Session 活得久，建计划后不修改节点、连接或初始 Tensor。
  `VARIABLE` 仅作为只读初始输入；不提供 assign/SGD/反向传播。
- 这是专门展示融合的 `lf11::FusionSession`，复用现有图表示与 kernel，
  **尚未接入 v9 的并行 Executor/registry 或 v10 的 MatMul primitive 分发**；
  未支持的算子明确报错，不声称整套历史 demo 均能切换到这个 Session。
- 同一 Session 的机器码缓存随对象释放；没有磁盘缓存、LRU、成本模型、
  LLVM 内嵌编译器或 GPU 后端。区域选择仅按合法性，不保证小张量值得 JIT。

v10 解决“同一个 MatMul 的机器码如何复用”；v11 解决“多个逐元素 op 如何编译成
一次循环”。二者的优化对象不同，这版不改动 v10 的实现与结果。
