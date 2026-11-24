# 把已有 C++ 算子交给 LLVM
一个检索模型对每个查询给一排候选打分。这里做三件事：除以温度，减去每个候选的对数采样概率，然后把和正例同 ID 的其他列压低。第 r 行的正例在第 r 列。公式参考 [TFRS Retrieval](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/tasks/retrieval.py) 和 [loss 层](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/layers/loss.py)，例子及 C++ 实现独立编写。

## 怎么读
1. 从 [ops.cpp](ops.cpp) 的四个循环看起。对数校正量只依赖候选列，所以第一个循环只跑列数次。
2. 看 [dispatch.cpp](dispatch.cpp) 的 interpreted。运行时拿到函数指针及输入输出槽号，一次调用处理一整个张量。再看 manual，它保留校正向量，每个分数在一个循环里算完。
3. 看 [demo.py](demo.py) 的 OPS、wrapper、compile_chain。wrapper 把执行表展开成 LLVM 调用。calls 模式把符号绑定到已有机器码。linked 模式在构建时额外保存 C++ bitcode，在运行时链接函数体、对齐调用方目标指令集，统一跑 O3 后用 MCJIT 取函数地址。
4. 对照 [外部调用 IR](ir/calls.ll) 和 [链接后的 IR](ir/linked.ll)。搜 `@program`、`@malloc(`、`@llvm.log`，沿跳转看每列取一次 log 的循环和后面按分数处理的循环。链接后四个步骤的调用全部被内联，仍有三处临时分配（一条列向量和两张分数矩阵）。内联和循环融合是两种不同的优化。

## 复现
安装 clang++、Python、NumPy 和 llvmlite 0.47，进入本目录运行 `python demo.py`。会重新生成两份 .ll。独立 NumPy 参考覆盖重复 ID、保留对角正例、概率裁剪以及不同表大小。先预热，随后交错测量各路径 31 次，取中位数。冷时间包括 IR 输出、优化和生成机器码，原生库和 bitcode 在计时前构建。

本机 256 × 1024 个 FP32 分数，解释调度 181.167 µs，JIT 调原生函数 184.041 µs，链接 bitcode 179.792 µs，手写融合 139.083 µs。两种 JIT 的首次编译分别用 4.734 和 19.953 ms。函数体可见后，LLVM 确实消除了调用；这组数据上的主要差距仍在按整张表分步计算。其他尺寸见 [原始记录](results.txt)。
