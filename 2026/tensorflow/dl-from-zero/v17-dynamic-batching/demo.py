"""Open-loop replay against a single synchronous CPU model worker."""
import os
for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import median
import time

import numpy as np


@dataclass
class Request:
    id: int
    arrival: float  # seconds from replay start, independent of previous completions
    x: np.ndarray


def pick(queues, now, limit, max_wait):
    ready = []
    for key, q in queues.items():
        if len(q) >= limit or now >= q[0].arrival + max_wait:
            ready.append(key)
    if not ready:
        return []
    key = min(ready, key=lambda k: queues[k][0].arrival)
    q = queues[key]
    batch = [q.popleft() for _ in range(min(limit, len(q)))]
    if not q:
        del queues[key]
    return batch


def predict(inputs, weights):
    hidden, output = weights[inputs.shape[1]]
    return np.maximum(inputs @ hidden, 0) @ output


def replay(requests, weights, limit, max_wait):
    queues = defaultdict(deque)
    outputs, waits, latencies, sizes = {}, [], [], []
    i = 0
    start = time.perf_counter()
    while i < len(requests) or queues:
        now = time.perf_counter() - start
        while i < len(requests) and requests[i].arrival <= now:
            req = requests[i]
            queues[(req.x.shape, req.x.dtype)].append(req)
            i += 1
        batch = pick(queues, now, limit, max_wait)
        if not batch:
            events = [q[0].arrival + max_wait for q in queues.values()]
            if i < len(requests):
                events.append(requests[i].arrival)
            remaining = min(events) - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)
            continue

        launched = time.perf_counter() - start
        predictions = predict(np.stack([r.x for r in batch]), weights)
        for req, row in zip(batch, predictions):
            outputs[req.id] = row.copy()
        finished = time.perf_counter() - start
        waits.extend(launched - r.arrival for r in batch)
        latencies.extend(finished - r.arrival for r in batch)
        sizes.append(len(batch))
    return outputs, [len(outputs) / finished, 1e6 * np.mean(waits),
                     1e6 * np.percentile(latencies, 99), np.mean(sizes)]


def check_policy():
    def request(i, t, width):
        return Request(i, t, np.empty(width))
    queues = {2: deque([request(0, 0, 2)]), 3: deque([request(1, .1, 3)])}
    assert not pick(queues, .5, 2, 1)
    queues[3].append(request(2, .6, 3))
    assert [r.id for r in pick(queues, .6, 2, 1)] == [1, 2]
    assert [r.id for r in pick(queues, 1, 2, 1)] == [0]


def main():
    check_policy()
    rng = np.random.default_rng(17)
    def matrix(*shape):
        return rng.normal(0, .05, size=shape).astype("f")
    weights = {w: (matrix(w, 256), matrix(256, 24)) for w in (128, 192)}
    for mode, n, interval in (("low", 128, .0015), ("high", 1024, .000003)):
        requests = [Request(i, i * interval, matrix(192 if i % 5 == 0 else 128))
                    for i in range(n)]
        expected = np.stack([predict(r.x[None, :], weights)[0] for r in requests])
        trials = {1: [], 8: []}
        for trial in range(4):
            for limit in ((1, 8) if trial % 2 else (8, 1)):
                outputs, metrics = replay(requests, weights, limit, .0004)
                assert set(outputs) == set(range(n))
                np.testing.assert_allclose(np.stack([outputs[i] for i in range(n)]),
                                           expected, rtol=1e-4, atol=2e-6)
                if trial:
                    trials[limit].append(metrics)
        print(mode, "offered_rps", round(1 / interval), "verified", n)
        for limit, series in trials.items():
            print("max_batch", limit, "completed_rps mean_queue_us p99_total_us avg_batch",
                  *(round(median(col), 2) for col in zip(*series)))


if __name__ == "__main__":
    main()
