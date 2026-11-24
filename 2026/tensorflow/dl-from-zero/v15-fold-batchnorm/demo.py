"""Fold adjacent Dense + inference BatchNorm once, then execute either plan."""
import os
for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns

import numpy as np


@dataclass
class Dense:
    weight: np.ndarray  # [input, output]
    bias: np.ndarray

    def __call__(self, x):
        y = x @ self.weight
        y += self.bias
        return y


@dataclass
class FrozenBatchNorm:
    mean: np.ndarray
    variance: np.ndarray
    gamma: np.ndarray
    beta: np.ndarray
    epsilon: float

    def __call__(self, x):
        y = x - self.mean
        y /= np.sqrt(self.variance + self.epsilon)
        y *= self.gamma
        y += self.beta
        return y


def fold(plan):
    optimized = []
    for layer in plan:
        if isinstance(layer, FrozenBatchNorm) and optimized and isinstance(optimized[-1], Dense):
            dense = optimized.pop()
            scale = layer.gamma / np.sqrt(layer.variance + layer.epsilon)
            optimized.append(Dense(dense.weight * scale,
                                   (dense.bias - layer.mean) * scale + layer.beta))
        else:
            optimized.append(layer)
    return optimized


def execute(plan, x):
    for layer in plan:
        x = layer(x)
    return x


def main():
    rng = np.random.default_rng(15)
    def sample(*shape):
        return rng.normal(size=shape).astype("f")
    width = 128
    bn = FrozenBatchNorm(sample(width), np.abs(sample(width)), sample(width),
                         sample(width), 1.e-4)
    bn.variance[0] = 0
    bn.gamma[1] = 0
    plan = [Dense(sample(64, width) / 8, sample(width)), bn]
    start = perf_counter_ns()
    folded = fold(plan)
    print("fold_once_us", (perf_counter_ns() - start) / 1000)
    print("plans", [[type(layer).__name__ for layer in p] for p in (plan, folded)])
    print("full output passes after GEMM: 5 -> 1")
    for batch in (1, 128, 2048):
        x = sample(batch, 64)
        expected, actual = execute(plan, x), execute(folded, x)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4)
        timings = [[], []]
        for i in range(44):
            for j in ((0, 1) if i % 2 else (1, 0)):
                begin = perf_counter_ns()
                execute((plan, folded)[j], x)
                elapsed = perf_counter_ns() - begin
                if i >= 3:
                    timings[j].append(elapsed / 1000)
        print("batch", batch, "max_abs_error", float(np.max(abs(actual - expected))),
              "original/folded median_us", *(round(median(t), 3) for t in timings))


if __name__ == "__main__":
    main()
