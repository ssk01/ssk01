# 让 eager 模型沿实际执行的路径求梯度

一个 Tensor 可以供多个下游操作使用。反向传播时，每一处使用都可能给它贡献一份梯度。GradientTape 保存实际执行的运算，倒序访问这些记录，把同一个 Tensor 收到的贡献相加。

```python
import numpy as np
from frontend import tensor
from tape import GradientTape

x = tensor(np.array([1, 2, 3], dtype="f"))
w = tensor(np.float32(2))
with GradientTape() as tape:
    tape.watch(w)
    s = x * w
    loss = (s * s + s).sum()
dw = tape.gradient(loss, w)
print(dw.numpy())  # 62
```

## 怎么读

1. 先手算上面的例子。s 的值是 [2,4,6]。乘法 s × s 的两个输入各给 s 一份 s；直接加上 s 又给它一份 1。所以 dL/ds = 2s + 1 = [5,9,13]。w 在三个位置共用，收到的梯度是 5×1 + 9×2 + 13×3 = 62。
2. 看 [frontend.py](frontend.py) 的 apply 和 [recording.py](recording.py)。沿用 v18 的 Value 与 Python 模型入口，前向实际调用同仓 v18 的 C++ 绑定。只在 eager kernel 返回后记一条操作，保存输入、实际输出，以及当时哪些输入正被追踪。这样稍后调用 watch 也有明确的起点。
3. 看 [tape.py](tape.py) 的 gradient。标量 loss 从梯度 1 出发，每个算子的全部下游消费者都已反传后，才执行它的局部反向。重复使用同一输入会累加两次。没有通往 loss 的路径时，对应输入返回 None。一次反传结束便释放记录和强引用。
4. 打开 [rules.cpp](rules.cpp)。Add、Sub、Mul、Square、Sigmoid、Mean 直接调用 [v9 GradientBuilder](../v9-op-registry/graph/gradients.h) 构建局部导数公式。按算子及各输入是否为标量缓存公式，执行时填入前向保存的数值和这一次传入的上游梯度。每个局部输入都作为占位符，v9 对广播标量的 ReduceSum 规则因而也适用于中间标量。全归约 Sum 的反向在 v22 补上，把上游标量梯度填到输入形状。
5. 最后看 [demo.py](demo.py) 的 train。模型和损失照常写，每步产生新的参数 Tensor。40 次 SGD 的梯度及更新后参数，每一步都与独立的双精度公式对照。

## 复现与实测

在本目录运行 `python run.py`，需要 C++17、pybind11、NumPy 和同仓的 v9、v11、v18。运行上述自定义片段可用 `python run.py my_model.py`。这里支持 CPU FP32、一阶导数、一个标量损失和一次性 tape。已包装的函数在 tape 中用 function.eager 执行；同一函数在 tape 外可继续走 v18 的追踪与融合路径。

- 七种算子的组合模型，对全部输入分量使用双精度中心差分，最大绝对误差 1.15×10⁻⁸ 以内。另测真实数据分支、空输入求和、共享值、未连接参数和较晚开始 watch 的情况。
- 40 步线性回归的均方误差从 1.625661 降到 0.000009921，目标参数为 2 和 −0.5，实得 1.994629 和 −0.500000。
- 4096 个元素上，普通前向、记录前向、完整 SGD 步的热中位数分别为 31.000、36.750 和 106.792 µs。计时覆盖 Python 分派和真实 C++ 运算；基准使用固定初始参数比较每步成本，连续更新的数值验证单独执行。[实测输出](results.txt)
