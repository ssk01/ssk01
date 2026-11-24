"""Exact exhaustive retrieval, with row ID as the deterministic tie breaker."""
import os
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np


def block_topk(scores, start, k):
    """Rows of the candidate table have ascending IDs inside this block."""
    count = min(k, scores.shape[1])
    values = np.empty((len(scores), count), scores.dtype)
    ids = np.empty((len(scores), count), np.intp)
    for q, row in enumerate(scores):
        threshold = np.partition(row, len(row) - count)[-count]
        higher = np.flatnonzero(row > threshold)
        ties = np.flatnonzero(row == threshold)[:count-len(higher)]
        selected = np.concatenate((higher, ties))
        order = np.lexsort((selected, -row[selected]))
        positions = selected[order]
        values[q] = row[positions]
        ids[q] = start + positions
    return values, ids


def merge(left, right, k):
    values = np.concatenate((left[0], right[0]), axis=1)
    ids = np.concatenate((left[1], right[1]), axis=1)
    best = np.lexsort((ids, -values), axis=1)[:, :k]
    return np.take_along_axis(values, best, 1), np.take_along_axis(ids, best, 1)


def retrieve(queries, items, k, block_size):
    """FP32 matrix inputs with finite dot products. ID is the candidate row number."""
    if queries.ndim != 2 or items.ndim != 2 or queries.shape[1] != items.shape[1]:
        raise ValueError("incompatible matrix shapes")
    if queries.dtype != np.float32 or items.dtype != np.float32:
        raise TypeError("expected float32 inputs")
    if not 1 <= k <= len(items) or block_size < 1:
        raise ValueError("require 1 <= k <= candidate count and positive block_size")
    best = None
    max_score_bytes = 0
    for start in range(0, len(items), block_size):
        scores = queries @ items[start:start+block_size].T
        max_score_bytes = max(max_score_bytes, scores.nbytes)
        local = block_topk(scores, start, k)
        del scores
        best = local if best is None else merge(best, local, k)
    return *best, max_score_bytes


def oracle(queries, items, k):
    scores = queries @ items.T
    ids = np.argsort(-scores, kind="stable", axis=1)[:, :k]
    return np.take_along_axis(scores, ids, 1), ids.copy()


def verify(result, expected):
    for actual, wanted in zip(result[:2], expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)


def main():
    # Across-block cutoff ties, an all-tied query, a short last block and k > block.
    q = np.array([[1,0], [0,0], [-1,0]], dtype="f")
    items = np.array([[1,0], [3,0], [3,0], [1,0], [3,0], [-2,0], [3,0]], dtype="f")
    for k in (1, 3, len(items)):
        for block in (1, 2, 4, 8):
            verify(retrieve(q, items, k, block), oracle(q, items, k))
    rng = np.random.default_rng(23)
    # Exact dyadic dot products keep scores comparable across different GEMM shapes.
    def matrix(shape):
        return rng.integers(-16, 17, shape, dtype=np.int16).astype("f") / np.float32(16)
    q, items = matrix((64, 64)), matrix((100_000, 64))
    expected = oracle(q, items, 10)
    sizes = [len(items), 16384, 4096, 1024]
    timings = {size: [] for size in sizes}
    for trial in range(9):
        for size in rng.permutation(sizes):
            start = perf_counter_ns()
            result = retrieve(q, items, 10, int(size))
            elapsed = perf_counter_ns() - start
            verify(result, expected)
            if trial >= 2:
                timings[size].append(elapsed / 1e6)
    print("64 queries x 100000 candidates, dim=64, K=10; all 640 (score, id) pairs exact")
    print("block  blocks  largest_score_MiB  traced_peak_MiB  retrieval_median_ms")
    for size in sizes:
        tracemalloc.start()
        result = retrieve(q, items, 10, size)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        verify(result, expected)
        print(size, (len(items)+size-1)//size, f"{result[2]/2**20:.3f}",
              f"{peak/2**20:.3f}", f"{median(timings[size]):.3f}")


if __name__ == "__main__":
    main()
