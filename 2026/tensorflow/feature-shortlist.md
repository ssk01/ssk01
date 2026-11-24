# TF 初始 commit feature 筛选清单 — dl-from-zero 后续版本选题

> 考证基准: TensorFlow 初始 commit `f41959ccb2d`(2015-11-06) + 论文 arXiv:1605.08695
> 筛选标准(用户定): ① 从 0 到 1 过程中真实需要的 ② 解决了问题的 ③ 对今天(2026, 搜广推 + 大模型)仍具实践价值

---

## 一、初始 commit 全部 feature 盘点(共 22 项未实现)

### A. 图/执行器层(4 项)

| # | Feature | 初始 commit 位置 | 今天价值(搜广推/LLM) | 兴趣 |
|---|---|---|---|---|
| A1 | **控制流原语 + frame 机**(Switch/Merge/Enter/Exit/NextIteration/LoopCond) | control_flow_ops.cc + executor.cc FrameState(2118 行) | 低(模型层框架已封装) | — |
| A2 | **图优化: CSE + 常量折叠** | optimizer_cse.cc(`OptimizeCSE` + consider_fn); 常量折叠 2016-01-25 加入 | ✅✅ LLM 推理优化核心(torch.compile/TensorRT); 搜广推推理延迟 | **有兴趣** |
| A3 | **动态子图执行(feed/fetch 每步指定)** | subgraph.cc(v1 只做静态 prune) | ✅ 训练/推理共用图, 线上按需取子图 | — |
| A4 | 成本模型 costmodel | costmodel.cc/costutil.cc | 低(调度优化, 系统内部) | — |

### B. 设备/分布式层(3 项)

| # | Feature | 位置 | 价值 | 兴趣 |
|---|---|---|---|---|
| B1 | **设备抽象 + 放置**(device/device_mgr/simple_placer) | device.cc/simple_placer.cc | ✅ 多卡训练、异构部署基础概念 | — |
| B2 | **图分区 + Send/Recv + rendezvous**(单机多设备切分) | graph_partition.cc + sendrecv_ops + rendezvous.cc | ✅ PS 训练机制(v2 地基, 闭环 v2) | — |
| B3 | FunctionLibrary(_Arg/_Retval/SymbolicGradient) | function.cc/h | ⚠️ TF2 tf.function 后代, 框架内部 | — |

### C. 状态/数据层(3 项)

| # | Feature | 位置 | 价值 | 兴趣 |
|---|---|---|---|---|
| C1 | **队列 + 数据管线**(FIFOQueue/RandomShuffleQueue + QueueRunner/Coordinator/input.py) | data_flow_ops.cc + python/training/queue_runner.py | ✅✅ 搜广推特征管线/tf.data 前身; LLM dataloader 同一概念 | — |
| C2 | 稀疏张量表示(SparseTensor = indices+values tuple) | sparse_ops.cc + python/ops/sparse_ops.py | ✅ 搜广推稀疏特征建模 | — |
| C3 | 查找表(LookupTable/HashTable 资源) | data_flow_ops.cc + lookup_interface.h | ⚠️ 特征 ID 映射场景 | — |

### D. 注册/元系统层(3 项)—— dl-from-zero 与真实 TF 差距最大的地基

| # | Feature | 位置 | 价值 | 兴趣 |
|---|---|---|---|---|
| D1 | **op 注册系统**(REGISTER_OP/OpDef/KernelDef/属性系统) | op.cc/op_def_builder.cc/kernel_def_builder.cc | ✅ 框架地基: 枚举 switch → 注册表("op 即数据") | — |
| D2 | shape 推断(OpShapeInferenceFn/common_shapes.py) | op.h + python/ops/common_shapes.py | ⚠️ 图构造期检查, 偏内部 | — |
| D3 | **GraphDef 序列化 + importer**(图 ↔ proto) | graph.proto + graph_constructor.cc + python/framework/importer.py | ✅✅ 图的存储/传输/上线载体 | — |

### E. 应用类 ops/kernels(5 项)

| # | Feature | 位置 | 价值 | 兴趣 |
|---|---|---|---|---|
| E1 | 张量操作全集(Gather/Concat/Slice/Reshape + linalg/image/string/parsing/io/random) | array_ops.cc 等 20 个 ops 文件 + 323 kernels | ✅ 通用(embedding_lookup 的 Gather 在 E2) | — |
| E2 | **embedding_lookup**(含 sparse 版本)—— embedding 分片基础原语 | python/ops/embedding_ops.py + array_ops Gather | ✅✅ 搜广推超大 embedding 核心原语 | — |
| E3 | summary/TensorBoard | summary_ops.cc + events_writer | ⚠️ 训练可视化 | — |
| E4 | GPU kernels(cuda) | kernels/*.cu.cc + gpu/ | ⚠️ 需硬件, 概念被 B1 覆盖 | — |
| E5 | **量化/低精度**(⚠️ 不在初始 commit 代码, 论文 v2 2016-05 描述 gemmlowp) | 论文 §5 quantization 段落 | ✅✅✅ LLM 推理绝对核心(GPTQ/AWQ/GGUF/int8); 搜广推 int8 上线 | **有兴趣** |

### F. Python 层(4 项)

| # | Feature | 位置 | 价值 | 兴趣 |
|---|---|---|---|---|
| F1 | variable_scope/变量作用域 | python/ops/variables.py + variable_scope.py | ⚠️ 建模习惯, 概念被 v3 覆盖大半 | — |
| F2 | optimizer 体系(GD/Momentum/Adagrad/RMSProp/Adam/Ftrl 基类) | python/training/optimizer.py 等 | ✅ 优化器实现模式(v2 有简化版) | — |
| F3 | saver/checkpoint | saver.py + saver.proto | 用户已否(学习 demo 无生产需求) | **已排除** |
| F4 | 训练工具套件(learning_rate_decay/moving_averages/input/training_util) | python/training/ | ⚠️ 工程便利件 | — |

---

## 二、筛选结论

### v5 = 图优化(A2: CSE + 常量折叠)

- **用户兴趣** ✅ + **三标准全过**: 论文 §5 明确 master 在优化阶段做 CSE/常量折叠; 初始 commit 实有 `optimizer_cse.cc`
- **解决了问题**: 图能跑 ≠ 图高效——同一子表达式被多个消费者各算一遍(CSE); 常量表达式每次 run 重算(常量折叠)
- **今天价值**: torch.compile / TensorRT / XLA 的前身——所有现代推理引擎的图优化管线都包含这两步; LLM 推理延迟优化核心
- 时间线考证: CSE 在初始 commit(2015-11-06); 常量折叠 2016-01-25 加入(commit `71184628900`, "Creates a local executor and executes a copy of the constant slice")

### v6 = 量化/低精度(E5)

- **用户兴趣** ✅; 论文 v2(2016-05)§5 描述(gemmlowp int8 内核)
- **诚实标注**: 不在初始 commit 代码里, 属开源后 1→N 早期
- **今天价值**: LLM 推理绝对核心(GPTQ/AWQ/GGUF/int8), 搜广推 int8 上线——三标准里的"今天价值"最强

### 排除项

| 排除 | 理由 |
|---|---|
| F3 checkpoint/saver | 用户明确否: "v5 没意义, 我是学习性demo, 不是完整的生产工具" |
| A1 控制流 | 用户评估: 搜广推/Transformer 模型用不到(现代框架已封装 RNN/动态控制流); 实现成本最高(frame 机 2118 行) |
| A4 costmodel / B3 FunctionLibrary / D2 shape 推断 / E3 summary / E4 GPU / F4 训练工具 | 偏系统内部或工程便利件, 概念价值低, 今天实践价值弱 |

---

## 三、路线图

```
v5  图优化(CSE + 常量折叠)   ← 当前版本, 已完成
v6  量化/低精度              ← 下一版(论文 v2 描述, 今天 LLM 推理核心)

后续候选(符合三标准, 未排期):
  C1  队列 + 数据管线        (搜广推特征管线/tf.data 前身)
  B1+B2  设备抽象 + 分区 Send/Recv  (v2 PS 的地基, 闭环分布式概念)
  E2  embedding_lookup/分片  (搜广推超大 embedding 核心原语)
  D1  op 注册系统            (dl-from-zero 与真实 TF 差距最大的地基)
  A3  动态子图执行           (feed/fetch 每步指定)
  D3  GraphDef 序列化        (图的存储/传输载体)
```

## 四、已确认的性能实验队列（2026-11-24）

七项均已实现并独立提交。从[性能实验阅读指南](dl-from-zero/PERFORMANCE-LABS.md)进入，每个示例均有运行命令、数值校验与实测记录。每项在 `dl-from-zero/` 下使用独立目录，保留前一版可单独阅读和运行的代码。用自行构造的图、输入和请求序列做对照。

- [x] **[① CPU/GPU 自动放置](dl-from-zero/v12-device-placement/README.md)**。用 `Add → MatMul → ReduceSum`，固定输入和输出在 CPU。根据单算子耗时、设备切换和同步成本先选出放置方案，再用同一输入实跑三节点的全部 8 种放法。核对数值，列出各方案的端到端中位耗时，报告自动方案与实测最快方案的差值和百分比。
- [x] **[② 已有 C++ 算子的 LLVM IR 组合 JIT](dl-from-zero/v13-bitcode-jit/README.md)**。参考 TensorFlow Recommenders 双塔召回的温度缩放、采样概率校正和误负样本过滤，自行实现 C++ 算子。对同一张分数表比较逐 op 执行、JIT 直接调用原生函数、链接算子 bitcode 后优化、手写融合循环。用重复商品 ID 验证过滤结果，检查优化后 IR 中的调用、每列校正项的计算位置和临时矩阵，分别记录编译和热执行耗时。[TFRS 召回任务](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/tasks/retrieval.py) · [校正与过滤实现](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/layers/loss.py)
- [x] **[③ 训练中的 Embedding 稀疏梯度](dl-from-zero/v14-sparse-grad/README.md)**。在 10 万行参数表中查找 `[7, 42, 7]`，用行号和对应的梯度表示一次反向传播，再执行普通 SGD。与稠密参考逐行对照更新后的权重，检查第 7 行累加两次贡献，其余未访问行保持原值。记录梯度字节数和训练步耗时。[TF IndexedSlices](https://www.tensorflow.org/api_docs/python/tf/IndexedSlices)
- [x] **[④ 推理时把 BatchNorm 折进权重](dl-from-zero/v15-fold-batchnorm/README.md)**。对一层 Dense 和使用固定统计量的 BatchNorm，提前把每个输出通道的缩放、偏移写入权重和偏置。用相同输入比较折叠前后的输出误差、执行图、完整张量遍历次数和推理耗时。[TF 推理图优化](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/tools/optimize_for_inference_lib.py)
- [x] **[⑤ 训练输入预取](dl-from-zero/v16-input-prefetch/README.md)**。用有界队列让后台线程在当前训练步执行时准备下一批数据，采用实际解码或特征变换。固定样本顺序、模型和线程配置，对比串行与预取的每秒样本数、训练线程等待输入的时间，核对样本顺序与数量。[tf.data 性能指南](https://www.tensorflow.org/guide/data_performance)
- [x] **[⑥ 推理服务动态合批](dl-from-zero/v17-dynamic-batching/README.md)**。兼容请求达到最大 batch 或最老请求等到时限时执行一次模型，再按请求拆回输出。分别回放低、高到达速率，对比逐请求执行与合批执行的吞吐、排队时间和端到端 P99，逐请求校验结果。[TensorFlow Serving batching](https://github.com/tensorflow/serving/blob/master/tensorflow_serving/batching/README.md)
- [x] **[⑦ TF2 风格的 eager 执行与函数追踪](dl-from-zero/v18-eager-tracing/README.md)**。在独立目录实现一个 Python 函数入口。同一份模型函数接收真实 Tensor 时立即调用现有 CPU kernel，接收符号 Tensor 时把运算记录在已有 Graph 上。缓存追踪结果后，支持逐 op 执行或交给 v11 融合执行。[TF 函数追踪](https://www.tensorflow.org/guide/function)

  **实现与验收**

  1. **复用算子。** 首版支持 FP32 的 Add、Sub、Mul、Square、Sigmoid、Mean、ReduceSum。直接使用 [v9 Tensor kernel](dl-from-zero/v9-op-registry/framework/tensor.h) 和 [Graph 构图入口](dl-from-zero/v9-op-registry/graph/graph.h)。现有 [v11 执行器](dl-from-zero/v11-loop-fusion/fusion.h) 可融合前五项，两个归约保留独立步骤。新代码负责分派、追踪及签名缓存。
  2. **追踪真实函数。** 以逐元素打分 `score(x,w,b) = sigmoid(x*w+b)` 和 `mean(score(...))` 为例，用户只写一份 Python 函数。导出追踪出的节点和执行步骤。检查共享中间值、多个返回值、标量广播；对不兼容形状和依赖符号张量值的 Python 分支给出清晰错误。
  3. **验证缓存语义。** 每个函数分别缓存签名，签名含各 Tensor 输入的 dtype、shape；普通输入值每次传入。依次使用形状 A、A、B、A，同形状换数值时结果跟着改变；核对 Python 函数体追踪 2 次、命中 2 次。追踪图和融合机器码的编译次数分开记录。
  4. **检验结果与耗时。** 用独立 FP32 数值参考核对 eager、逐 op 图、融合图三条路径，逐算子覆盖再跑组合模型。分别报告冷追踪、首次融合编译、热调用中位耗时及 kernel 调用次数。验收时提供一条可运行命令、一份图/计划和一张三路对照表。

## 五、第二批性能与训练实验

- [x] [v19 动态合批与 JIT](dl-from-zero/v19-dynamic-batch/README.md)。固定请求与批次，对照三种缓存策略的追踪、编译次数和冷热 P99。
- [x] [v20 长链设备放置](dl-from-zero/v20-chain-placement/README.md)。8 节点全测 256 种放置，20 节点对全部估价验证 DP，并比较真机候选。
- [x] [v21 单元素 C++ 算子](dl-from-zero/v21-scalar-jit/README.md)。核对整张量、单元素、手写融合的 IR 和实测，单独测关闭向量化的影响。
- [x] [v22 eager 自动求导](dl-from-zero/v22-eager-tape/README.md)。复用 v9 局部反向规则，用共享分支、标量广播、有限差分和连续 SGD 更新验证。

## 六、中间张量的三个实验

- [x] [v23 分块精确 Top-K](dl-from-zero/v23-streaming-topk/README.md)。与稳定全排序逐项核对分数和 ID，比较分数矩阵、可追踪分配和耗时。
- [x] [v24 激活重算](dl-from-zero/v24-activation-recompute/README.md)。同一 16 层网络比较全保存以及每 2、4 层分段，在完整 SGD 步上测激活峰值和重放算子数。
- [x] [v25 前向查表与 pooling 融合](dl-from-zero/v25-embedding-pooling/README.md)。固定行寻址和累加实现，用均匀与热门 ID 测是否值得省去中间向量。
