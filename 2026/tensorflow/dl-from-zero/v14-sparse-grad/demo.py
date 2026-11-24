"""Gather backward and vanilla SGD. Run with Python and NumPy."""
from dataclasses import dataclass
from time import perf_counter_ns
from statistics import median

import numpy as np


@dataclass
class IndexedSlices:
    indices: np.ndarray
    values: np.ndarray
    dense_shape: tuple

    def apply_sgd(self, table, lr):
        if table.shape != self.dense_shape:
            raise ValueError("gradient shape differs from parameter")
        # Fancy indexing with -= would lose contributions for repeated indices.
        np.add.at(table, self.indices, -lr * self.values)


def step(table, ids, target, lr, sparse):
    looked_up = table[ids]
    residual = looked_up - target
    # Gradient of 0.5 * sum((lookup - target)**2) for each occurrence.
    if sparse:
        grad = IndexedSlices(ids, residual, table.shape)
        grad.apply_sgd(table, lr)
        return ids.nbytes + residual.nbytes
    grad = np.zeros_like(table)
    np.add.at(grad, ids, residual)
    table -= lr * grad
    return grad.nbytes


def main():
    rng = np.random.default_rng(14)
    before = rng.normal(size=(100_000, 64)).astype(np.float32)
    ids = np.array([7, 42, 7], dtype=np.int32)
    target = rng.normal(size=(ids.size, before.shape[1])).astype(np.float32)
    lr = np.float32(0.01)
    dense, sparse = before.copy(), before.copy()
    dense_bytes = step(dense, ids, target, lr, False)
    sparse_bytes = step(sparse, ids, target, lr, True)
    expected7 = before[7] - lr * (2 * before[7] - target[0] - target[2])
    np.testing.assert_allclose(sparse[7], expected7, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sparse, dense, rtol=1e-6, atol=1e-6)
    changed = np.flatnonzero(np.any(sparse != before, axis=1))
    np.testing.assert_array_equal(changed, [7, 42])

    samples = {False: [], True: []}
    for turn in range(32):
        for mode in ([False, True] if turn % 2 else [True, False]):
            start = perf_counter_ns()
            step(sparse if mode else dense, ids, target, lr, mode)
            elapsed = perf_counter_ns() - start
            if turn >= 3:
                samples[mode].append(elapsed / 1000)
    np.testing.assert_allclose(sparse, dense, rtol=2e-6, atol=2e-6)
    print("changed rows", changed.tolist(), "verified rows", len(dense))
    print("gradient payload bytes (dense, sparse)", dense_bytes, sparse_bytes)
    print("median training step us (dense, sparse)",
          *(round(median(samples[k]), 3) for k in (False, True)))


if __name__ == "__main__":
    main()
