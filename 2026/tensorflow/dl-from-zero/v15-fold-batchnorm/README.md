# 把推理用的 BatchNorm 折进 Dense
训练结束后，BatchNorm 的均值、方差、缩放和偏移都固定了。假设 Dense 的第 j 列权重算出第 j 个输出，那么这个输出的所有权重都能提前乘同一个系数。

```text
s[j]      = gamma[j] / sqrt(variance[j] + epsilon)
W2[:, j]  = W[:, j] * s[j]
b2[j]     = (b[j] - mean[j]) * s[j] + beta[j]
output    = x @ W2 + b2
```

## 怎么读、怎么跑
进入本目录运行 `python demo.py`（依赖 NumPy）。打开 [demo.py](demo.py)，从 FrozenBatchNorm 的四行计算读起，对照上式展开 Dense 的输出。再读 fold：扫描线性计划，遇到相邻的 Dense 和固定统计量的归一化层就生成一份新权重。最后看 execute，优化前后的计划走同一个推理入口。

本例把两个层折成一个。跟在矩阵乘法后面的整张输出遍历由五次（加偏置、减均值、除标准差、乘 gamma、加 beta）降到一次（加新偏置）。按代码中的数组运算计数，逐通道系数计算另计。固定单线程配置后，一次折叠用 19.125 µs，batch 128 的推理中位数从 38.042 降到 9.417 µs。三个 batch 的最大绝对误差为 0.000214，按 FP32 绝对与相对容差逐元素校验，也覆盖了零方差和零缩放通道。训练时使用本批统计量的归一化有不同的公式。[完整计时](results.txt)
