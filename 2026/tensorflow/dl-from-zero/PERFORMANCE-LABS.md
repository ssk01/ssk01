# v12–v25 性能实验阅读指南

想搞清楚“同一个 Python 模型怎样从一串函数调用变成一次融合循环”，从 **v18 → v11 → v13** 读。先在 v18 看见一行乘法怎样变成一个节点，再去 v11 看几个节点怎样生成一个循环，最后用 v13 检验把原始 C++ 函数体交给 LLVM 能走多远。想看“这一段应该放 CPU 还是 GPU”，可直接从 v12 开始。

| 想弄明白什么 | 先打开 | 运行（在对应目录） | 运行时看什么 |
|---|---|---|---|
| 各算子分别放哪台设备 | [v12 自动放置](v12-device-placement/README.md) | `sh run.sh` | 先选方案，再看八种实测及选错的代价 |
| LLVM 能把原算子内联、融合到哪一步 | [v13 bitcode JIT](v13-bitcode-jit/README.md) | `python demo.py` | 四条路径，优化后的调用点、临时分配与时间 |
| 查三次 embedding 为什么只更新两行 | [v14 稀疏梯度](v14-sparse-grad/README.md) | `python demo.py` | 第 7 行收到两份梯度，十万行权重逐行核对 |
| 推理时能不能提前消掉一层 | [v15 BatchNorm 折叠](v15-fold-batchnorm/README.md) | `python demo.py` | 展开一个通道的公式，比较两张执行计划 |
| 训练时能隐藏多少输入准备时间 | [v16 输入预取](v16-input-prefetch/README.md) | `python demo.py` | 固定样本与训练步，比较主线程等待和样本吞吐 |
| 服务端什么时候凑批、什么时候发车 | [v17 动态合批](v17-dynamic-batching/README.md) | `python demo.py` | 低、高负载的实际批量、排队和 P99 |
| eager 怎样复用旧算子，追踪后怎么执行 | [v18 eager 与函数追踪](v18-eager-tracing/README.md) | `python run.py` | 同一份模型的三种执行路径和两类缓存 |

## 第二批，从已有实验往下读

| 路线 | 新实验和阅读起点 | 复现命令 |
|---|---|---|
| v17 + v18 → v19 | [动态合批与 JIT](v19-dynamic-batch/README.md)。先看同一批请求的三行结果，再分别找到 Python 图和机器码的缓存键。 | `python run.py` |
| v12 → v20 | [长链自动放置](v20-chain-placement/README.md)。手算结束在 CPU、GPU 的两笔账，再对照 8 节点全部真机结果。 | `sh run.sh` |
| v13 → v21 | [单元素算子 JIT](v21-scalar-jit/README.md)。从一个分数的公式追到外层循环，最后用关闭向量化的对照解释时间差。 | `python demo.py` |
| v18 → v22 | [eager 自动求导](v22-eager-tape/README.md)。从共享值的两条下游分支往回走，跟踪同一参数的梯度如何相加，再跑 40 步 SGD。 | `python run.py` |

命令在各自目录执行。v20 和 v12 同样需要 macOS Metal；v21 和 v13 共用 llvmlite 工具链；v19、v22 沿用 v18 的 C++17 与 pybind11 环境。

## 三个观察中间张量的实验

| 从哪个问题开始 | 怎么读 | 在实验目录运行 |
|---|---|---|
| 只取前 10 名，是否要同时存十万列分数？ | [v23 精确 Top-K](v23-streaming-topk/README.md)。手算块内前 K 为什么足够，再看跨块同分的结果和峰值内存。 | `python demo.py`（Python 3.11+、NumPy） |
| 训练时少存一些激活，要补做多少前向？ | [v24 激活重算](v24-activation-recompute/README.md)。沿 v22 的 tape 看一段函数怎样重放，再对照“前向结束”和“整步峰值”两列。 | `sh run.sh`（v22 环境） |
| 查到的行能直接加到输出吗？ | [v25 Embedding pooling](v25-embedding-pooling/README.md)。先算一个重复 ID 的小例子，再看同一段累加循环的输入来自哪里，对照均匀与热门行号。 | `sh run.sh`（C++17） |

## 从一行模型代码追下去

1. **第一次读，盯住一个数。** 打开 [v18 的 model](v18-eager-tracing/demo.py)。对 x=2、w=0.5、b=1，先手算出 sigmoid 之前的结果 2。eager 下每一步都能拿到实际数值。去 [apply](v18-eager-tracing/frontend.py) 看同一行乘法换成符号输入后怎样只留下节点编号。
2. **第二次读，盯住一次遍历。** 对照 [v18 实际计划](v18-eager-tracing/results.txt) 与 [v11 的 region/step 讲解](v11-loop-fusion/FUSION-PLAN-EXPLAINED.md)。mul、add、sigmoid 可以在同一个元素上连续算完。mean 要汇总全部分数，单独执行。被圈起来的节点是 region；执行器实际调用的一项工作是 step。
3. **第三次读，盯住一块内存。** 在 [v13 的 C++ 解释器](v13-bitcode-jit/dispatch.cpp) 找到两张临时分数矩阵。在 [链接后的 IR](v13-bitcode-jit/ir/linked.ll) 搜 `@malloc(` 和 `@llvm.log`。四个原算子的调用消失以后，两张矩阵仍有分配。手写融合版只保留一条按候选列计算的校正向量。

## 运行环境

记录来自 Apple M4 Pro。v12 需要 macOS、Metal 和 Apple 命令行编译工具；它实际执行 GPU 工作。v13 使用 clang++ 和 llvmlite，v18 使用 C++17 和 pybind11，两者都在本机编译代码。v14–v17 是独立的 NumPy 原型，可以从任意一个开始。Python 实测版本 3.13.5，NumPy 2.4.1，llvmlite 0.47.0，pybind11 3.0.4。准备一个 Python 环境后可运行 `python -m pip install numpy 'llvmlite==0.47.0' pybind11`。

每个目录的 README 都给出对照方法和本机数据，results.txt 是对应的实测输出。设备选择、队列延迟和热执行时间随硬件与负载变化；复现时先核对数值、图和调用次数，再比较耗时。
