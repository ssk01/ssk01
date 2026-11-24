# dl-from-zero — 从 0 到 1 复刻 TensorFlow

本次 JIT / primitive cache 功能从[阅读导览](READING-GUIDE.md)开始：项目结构、改动清单、代码调用链和运行对照。

> 目标不是实现一个"能用"的深度学习框架, 而是**复盘 TF 的架构概念**:
> 每一版解决一个 TF 里的核心设计问题, 用最小代码讲清概念, 抛弃 323 个 kernel 那样的细节。

原理与性能归因见 [oneDNN MatMul 代码生成与成本模型](JIT-MATMUL-COST-MODEL.md)：JIT 编译过程、AMX 成本模型、多级缓存手算和 GEMV/点积。

v12–v25 的十四个独立实验从[性能实验阅读指南](PERFORMANCE-LABS.md)进入，可按自动放置、LLVM JIT、训练与推理优化或 eager 函数追踪选读。

[v26 的 12 个神经网络实验](v26-atomic-experiments/README.md)把小模型当作框架测试，从函数拟合、共享权重到正则化，可以按编号单独运行。

## 目录

```
dl-from-zero/
├── v0-linear/       最小可跑框架: Graph / Node / 手写 autodiff / Session
├── v1-prune/        图裁剪(训练图→推理图) + Python binding + 逻辑回归
├── v2-ps-worker/    PS/Worker 分布式训练(单机多进程)
├── v3-concurrent/   TF-like 图/运行时状态分离, 同一张图可并发推理
├── v4-grad/         独立梯度子图(对应 TF gradients.py)
├── v5-opt/          图优化: CSE + 常量折叠(对应 optimizer_cse.cc + constant_folding.cc)
├── v6-quant/        量化/低精度推理: int8 (对应首个量化 commit ca4e053aa52 + 论文 §5)
├── v7-parallel/     执行队列(op 并发执行) + 设备放置(simple_placer) + SME2/AMX + Metal (对应 commit 1 的 executor/threadpool/simple_placer/GPU)
├── v8-graph-partition/ 图分区 + Send/Recv (跨设备数据传输) + rendezvous (对应 commit 1 的 graph_partition.cc + IntraProcessRendezvous)
├── v9-op-registry/  op/kernel 注册与分发
├── v10-primitive-cache/ 二维 MatMul + primitive 对象 + JIT 代码缓存
├── v11-loop-fusion/ 逐元素图融合 + 标量 SSA + 原生 CPU kernel 生成
├── v12-device-placement/ CPU/GPU 自动放置与八种执行方案
├── v13-bitcode-jit/ 推荐打分的 C++ bitcode 组合 JIT
├── v14-sparse-grad/ Embedding 稀疏梯度与 SGD
├── v15-fold-batchnorm/ 推理时折叠 Dense 和 BatchNorm
├── v16-input-prefetch/ 训练输入的有界预取
├── v17-dynamic-batching/ 按批量和截止时间调度推理
├── v18-eager-tracing/ TF2 风格 eager、函数追踪与融合
├── v19-dynamic-batch/ 动态 batch 的追踪与机器码复用
├── v20-chain-placement/ 长链 CPU/GPU 放置与动态规划
├── v21-scalar-jit/ 单元素 C++ 算子与 LLVM 向量化对照
├── v22-eager-tape/ eager 自动求导和 SGD
├── v23-streaming-topk/ 分块点积与精确 Top-K
├── v24-activation-recompute/ 反向时重算中间激活
├── v25-embedding-pooling/ 前向查表与加权 pooling 融合
├── v26-atomic-experiments/ 12 组可单独运行的神经网络训练测试
└── experiments/     JIT MatMul 主线验证及早期探索（见实验索引）
```

每版 = 上一版 + 一个新概念。建议按顺序读。v10 直接复用 v9 的框架代码；关注本次改动可从[阅读导览](READING-GUIDE.md)进入，无需先读完历史版本。

---

## v0-linear — 最小可跑框架

- **概念**: 计算图怎么表示(Graph + Node + inputs)、op 怎么执行(前向/反向 switch)、Session 怎么跑(拓扑排序)、反向怎么算(每个 op 手写链式法则, 逆拓扑遍历)
- **能跑**: `y = a*x + b` 线性回归, 200 轮收敛到 a≈1.97, b≈2.99
- **局限(留给后续版本)**: 值存在 Node 里(图有状态)、backward 是手写单独一趟、没有 Python 层
- 文件: `graph/graph.h` `kernels/kernels.h` `session.h` `framework/tensor.h` `main.cpp`

## v1-prune — 图裁剪

- **概念**: 训练图 → 推理图。从 fetch/target 反向 BFS, 只保留可达节点(复刻 TF `PruneForReverseReachability`), loss/梯度子图整段被剪
- **加分项**: pybind11 Python binding(对应 TF 三层 API 的 Python 层)、逻辑回归跑通信用卡欺诈(AUC 0.936)
- 文件: `graph/prune.h` `bindings/lfpy.cpp` `credit_card_fraud.py`

## v2-ps-worker — PS/Worker 分布式

- **概念**: 参数放不下/算不过来怎么办。ClusterSpec(job/task)、transport(TCP+pickle)、ps_server(存参+收梯度+优化器)、worker(前向+反向)、master 协调;同步/异步两种更新模式;mini-batch SGD
- **考证**: TF 初始提交**没有** PS 概念(无 distributed_runtime/ClusterSpec/grpc), 只有单进程多设备的地基(graph_partition 的 Send/Recv、rendezvous、device_mgr);分布式是 2016 年才加的
- 文件: `ps_lib/{cluster,transport,ps_server,worker,master,optimizers,model,graph_placer}.py` `train_ps.py` `README.md`(模块设计文档)

## v3-concurrent — 图/运行时状态分离

- **概念**: 为什么变量值不能放 Node 里? TF 分三层——图节点纯静态 / 每次 run 的临时值(Executor Entry)/ 变量持久状态(VariableOp 的 Var)。改成 RunState(每 run 局部)+ Session 持有变量 → **同一张图可以并发推理**
- **加分项**: sgd_step 优化器节点变真能用(不再手动更新)、执行计划缓存(图只编译一次)
- 文件: `runtime.h` `session.h` `graph/graph.h` `main.cpp`(8 线程并发 demo)

## v4-grad — 独立梯度子图

- **概念**: 反向传播不是"手写 backward 遍历", 而是**把梯度建成图里的节点**(对应 TF `gradients.py`)。梯度子图与正向同图 → 训练 fetch 优化器节点即触发、推理 prune 自动剪掉、与正向统一走 forward switch
- **加分项**: RunState 改稠密数组按 `node->id` 索引(对应 TF executor 编译期定槽 + `vector<Entry>`), 弃用哈希表; 标量变量梯度用 `reduce_sum` 归约
- 文件: `graph/gradients.h` `graph/graph.h` `runtime.h` `session.h`

## v5-opt — 图优化: CSE + 常量折叠

- **概念**: 图能跑 ≠ 图高效。执行前加编译期 pass(对应论文 §5 master 优化阶段): **CSE** 哈希 (type, 输入, 常量值) 合并重复子表达式(`optimizer_cse.cc`, 初始 commit 实有); **常量折叠** 输入全为常量的子图用同一个 forward 求值后原地转成 CONST(`constant_folding.cc`, 2016-01-25 加入)。与 v1 的 prune 构成图优化三件套 DCE / CSE / 常量折叠
- **加分项**: 过滤规则逐条对应 TF `Equivalent()`(is_stateful / attrs / 输入全等 / 交换律规范化); Session run 前自动跑 pass pipeline(CSE → 折叠 → CSE), Graph 加结构代数 `generation` 让编译缓存自动失效
- 文件: `graph/optimize.h` `graph/graph.h` `session.h` `main.cpp`(4 个 demo: CSE / 折叠 / 负例 / 三 pass 串联)

## v6-quant — 量化/低精度推理

- **概念**: fp32 不是免费的——推理瓶颈在带宽和算力。训练好的模型把权重/激活压到 int8(对应 TF 首个量化 commit `ca4e053aa52`, 2016-04-22 + 论文 v2 §5): `QuantizeV2`(min/max → int8, MIN_COMBINED) → `QuantizedMatMul`(int8×int8, int32 累加, offset 即 zero-point 雏形) → `Dequantize`; 图层面把 matmul 替换成三件套, 权重静态烘焙成 int8 常量(freeze), 激活范围由校准数据统计
- **加分项**: 公式逐条对应 2016 源码(含 epsilon nudge、QuantizationRangeForMultiplication 的精确输出范围); 诚实标注 gemmlowp 快路径当时被 `if(false && ...)` 禁用、实际跑 ReferenceGemm; CSE 哈希加入 qmin/qmax 防误合并; demo 验证 int8 推理 AUC 几乎不掉点(0.8807 → 0.8805)
- 文件: `kernels/quantize.h` `graph/quantize.h` `graph/graph.h` `kernels/kernels.h` `main.cpp`(demo 5: 校准 → 量化 → fp32 vs int8)

---

## v7-parallel — 并发执行 + 多设备

- **概念**: 执行不再单线程拓扑遍历 —— op 就绪即可并发跑(TF `executor.cc` 的 ready queue + threadpool): 图按依赖拆成执行队列, worker 线程池消费就绪 op; 设备放置(simple_placer): 每个 Node 带 device 字符串, 无显式指定时按 kernel 支持度自动放置; CPU 设备补上**手写 SME2 asm GEMM**(M4 AMX): `fmopa` 外积累加进 ZA tile, 对应 commit 1 的 Eigen CPU matmul; GPU 设备用手写 Metal compute shader(`metal_matmul.metal`)
- **加分项**: 手写 SME2 asm 的踩坑记录全在 `sme2_gemm.h` 头注释(st1w 在 M4 上存整个 64B ZA tile → 越界 48B; **M4 每次 smstart/smstop 清零 callee-saved d8-d15** → asm 必须声明 v8-v15 clobber); demo 7 诚实数字: matvec 只用 ZA 单列(1/4 tile)且未 unroll, SME2 反而慢 0.49x; GEMM 4×4 每指令 16 MAC, 2.7x / ~9 GFLOPS; ZA 多线程并发互相覆盖 → mutex 串行化 ZA 段, demo 5 打印诚实加速比(0.997x)
- 文件: `core/executor.h` `core/place.h` `core/threadpool.h` `kernels/sme2_gemm.h` `kernels/metal_matmul.metal` `core/metal_matmul.mm` `main.cpp`(demo 5: 执行队列; demo 6: 设备放置; demo 7: SME2/AMX 实测), 详见本目录 README.md

---

## v8～v10 — 从跨设备执行到代码复用

- [v8-graph-partition](v8-graph-partition/README.md)：图分区、Send/Recv 与 rendezvous，连接跨设备执行。
- [v9-op-registry](v9-op-registry/README.md)：把 op 定义与 kernel 实现放进 registry，执行器按类型和设备分发。
- [v10-primitive-cache](v10-primitive-cache/README.md)：在 registry 下接入独立 `MatMul2D`，用描述查找 primitive，复用 LIBXSMM 生成的代码；自己实现 LRU、代码所有权和真实生成统计。缓存不保存输入、权重或输出。

v10 的证据先来自[独立 MatMul 实验](experiments/jit-matmul/README.md)，再测完整 Session 请求。FP32 主 case 的生成 kernel 比 Accelerate 快约 13%；TF 混合请求容量 2→8 的总耗时约 23.185→9.747 ms，热缓存与 Accelerate 基本持平。当前仅验证 M4 Pro、单请求线程、二维前向；BF16、训练和并发未完成。

阅读入口：[改动与代码导览](READING-GUIDE.md) · [四阶段规划](primitive-cache-plan.md) · [实验索引](experiments/README.md)。

---

## 演进脉络(为什么这么排)

```
v0  手写 backward + 值在 Node 里    → 图有状态, 不能并发
v1  图裁剪                        → 训练图/推理图分离
v2  分布式                        → 变量放远一点(PS)
v3  状态从图里挪出去              → 同一张图可并发跑
v4  反向也变成图                  → 梯度子图统一进图, prune 自然剪掉
v5  执行前先优化图                → CSE/常量折叠, 编译期消除浪费 (三件套: DCE/CSE/折叠)
v6  推理用低精度                  → int8 量化, 带宽/算力降 4x, 精度几乎无损
v7  并发执行 + 多设备            → executor/threadpool + simple_placer + AMX/Metal
v8  跨设备图分区                  → Send/Recv + rendezvous
v9  op/kernel 注册                → 定义、实现与执行分发解耦
v10 primitive cache              → 按描述复用 JIT 代码，减少重复准备
```

v4 反过来验证了 TF 最核心的设计直觉:**训练和推理的差别, 从"运行时标记"变成"图结构上的可达性"**——这就是 `gradients.py` 把梯度建成子图的意义。v5/v6 则覆盖了 TF 推理落地的两条主线: 编译期消除浪费(图优化) + 低精度计算(量化)。

## 运行

历史版本按各自 README 使用 `make` 或 Python 入口；v10 使用 CMake/CTest，构建与容量对照命令见 [v10 README](v10-primitive-cache/README.md#复现与验证)。

## v11 — 类 XLA 的逐元素融合

[v11-loop-fusion](v11-loop-fusion/README.md) 复用现有 Graph/Tensor，将连续加乘/平方和 SwiGLU 子图编译成一个 CPU 循环。包括融合边界、机器码缓存、正确性测试、首次编译成本与热运行对比。当前为独立的 CPU 前向 FusionSession，尚未接入并行 Executor 或 MatMul primitive 分发。
