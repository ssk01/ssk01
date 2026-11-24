# 同一份 Python 模型，立即执行或追踪成图

```python
from frontend import Function, tensor
import numpy as np

@Function
def model(x, w, b):
    s = (x * w + b).sigmoid()
    return s, s.mean()

args = tensor(np.array([1, 2], dtype="f")), tensor(np.float32(.5)), tensor(np.float32(1))
scores, average = model.eager(*args)       # 立即得到数值
scores, average = model(*args, fuse=False) # 追踪后按节点执行
scores, average = model(*args)             # 同一张图交给 v11 融合
print(scores.numpy(), average.numpy())
```

## 怎么运行

在本目录用 `python run.py` 构建绑定、运行数值检查、打印图和计划并测时。需要 C++17 编译器、Python、NumPy 和 pybind11；可以用 `python -m pip install numpy pybind11` 安装 Python 依赖。也可以把上面的代码存成自己的脚本，然后运行 `python run.py my_model.py`。绑定和融合动态库都在临时目录中构建。

## 沿着一次乘法读代码

1. 先读 [demo.py](demo.py) 的 score 和 model。模型只写一次，返回分数向量及其均值。再看 [frontend.py](frontend.py) 的 Value.__mul__ 和 apply。
2. 输入带实际数据时，apply 调 _native.eager；沿 [native.cpp](native.cpp) 的 eager 找到 [v9 的 tensor_mul](../v9-op-registry/framework/tensor.h)。七种运算都走已有的 CPU 实现，Python 负责选择调用方式。
3. 第一次调用图模式时，Function.trace 为三个参数各建一个占位符，用带节点编号的 Value 调用原 Python 函数。此时乘法只在 [v9 Graph](../v9-op-registry/graph/graph.h) 里添一个 Mul 节点。返回的两个编号成为图的两个输出。下次输入的类型和形状相同，直接传入本次数据运行缓存的图。
4. 看 Trace.plan 和 [v11 的 FusionSession](../v11-loop-fusion/fusion.h)。同一追踪结果可各自懒建逐 op 和融合执行计划。生成融合代码时，v11 从输出往输入找可合在一起的逐元素计算。需要返回或由多个节点共用的中间值会保留；Mean 另走归约 kernel。
5. 最后读 [实测图与执行计划](results.txt)。图里节点 3、4、5 分别是乘、加和 sigmoid，融合后由一次调用产生整张分数表；节点 6 再求均值。这张表既要返回，也供均值使用，只计算一次。

## 验证和实测

A、A、B、A 连续输入中，A 的三个实参形状分别为 (16384,)、(16384,) 和标量，B 使用二维分数。四次都换了输入值并与 NumPy 参考对照。实测模型 Python 函数体执行两次，签名命中两次，各形状的计划各编译一个融合 kernel。编译缓存和图缓存分开计数。逐算子校验覆盖 Add、Sub、Mul、Square、Sigmoid、Mean、ReduceSum，另外覆盖共享中间值、多个返回值、标量广播、空输入求和及错误输入。

| A 上同一个前向函数 | 热调用中位数 | 每次实际 kernel 调用 |
|---|---:|---:|
| eager | 52.083 µs | 4 |
| 逐 op 图 | 66.000 µs | 4 |
| 融合图 | 43.000 µs | 2 |

本次 A 冷追踪为 41.875 µs，逐 op 计划初始化为 19.875 µs，首次融合计划构建（含启动 C++ 编译器、编译并加载动态库）为 518.254 ms。热计时含 Python 调用和返回值包装。v11 的 Feeds 按值持有张量，绑定会拷贝输入，执行器也会拷贝取回的输出；这里保留了用户调用实际支付的成本。表中数值来自同一次运行。

## 和 TensorFlow 2 的关系

TF2 默认 eager，tf.function 能将 Python 数值函数追踪成可复用的图。训练端还提供 GradientTape 记录运算并求导、Keras 组织层和可训练参数，部署端可导出 SavedModel。这里实现了 CPU FP32 的前向执行、函数追踪和可选 v11 融合。示例按精确 dtype 和 shape 缓存，支持等形与标量广播；依赖符号数值的 Python 分支会报错。传入的 Tensor 可以每次换值，追踪时遇到的普通 Python 标量会成为该图的常量。[TF2 行为变化](https://www.tensorflow.org/guide/migrate/tf1_vs_tf2) · [函数追踪](https://www.tensorflow.org/guide/function) · [训练与导出](https://www.tensorflow.org/guide/basics)
