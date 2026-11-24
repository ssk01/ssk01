"""Freeze the v17 batcher's dispatch schedule, then replay against each policy."""
from collections import defaultdict, deque
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time

import numpy as np
from function import Function, tensor

root = Path(__file__).resolve().parent
spec = spec_from_file_location("batching", root.parent / "v17-dynamic-batching/demo.py")
batching = module_from_spec(spec)
spec.loader.exec_module(batching)


def dispatch_schedule(requests, limit=8, timeout=.0004):
    queues = defaultdict(deque)
    i, batches = 0, []
    while i < len(requests) or queues:
        events = [q[0].arrival + timeout for q in queues.values()]
        if i < len(requests):
            events.append(requests[i].arrival)
        now = min(events)
        while i < len(requests) and requests[i].arrival <= now:
            r = requests[i]
            queues[(r.x.dtype, r.x.shape)].append(r)
            i += 1
        while batch := batching.pick(queues, now, limit, timeout):
            batches.append((now, batch))
    return batches


def replay(fn, schedule):
    outputs, latencies = {}, []
    w, b = tensor(np.float32(.75)), tensor(np.float32(-.2))
    start = time.perf_counter()
    for release, batch in schedule:
        delay = start + release - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        x = tensor(np.stack([r.x for r in batch]))
        rows = fn(x, w, b).numpy()
        for request, row in zip(batch, rows, strict=True):
            outputs[request.id] = row.copy()
        end = time.perf_counter() - start
        latencies.extend((end - r.arrival) * 1000 for r in batch)
    return outputs, np.percentile(latencies, 99)


def score(x, w, b):
    return (x*w+b).sigmoid()


def main():
    rng = np.random.default_rng(19)
    requests = []
    for burst, size in enumerate([1, 7, 8, 3, 5, 8] * 6):
        for _ in range(size):
            requests.append(batching.Request(len(requests), burst * .002,
                                             rng.normal(size=64).astype("f")))
    schedule = dispatch_schedule(requests)
    print("requests", len(requests), "batches", len(schedule),
          "distinct batch sizes", sorted({len(b) for _, b in schedule}))
    expected = np.stack([1/(1+np.exp(-(r.x*.75-.2))) for r in requests])
    for policy, counts in (("exact", (5, 5)), ("shared", (5, 1)), ("dynamic", (1, 1))):
        fn = Function(score, policy)
        p99 = []
        for _ in range(4):
            out, latency = replay(fn, schedule)
            assert set(out) == set(range(len(requests)))
            np.testing.assert_allclose(np.stack([out[r.id] for r in requests]), expected,
                                       atol=2e-6, rtol=2e-6)
            p99.append(latency)
        assert (fn.body_calls, fn.compilations) == counts
        print(policy, "traces", fn.body_calls, "compiles", fn.compilations,
              "cold_P99_ms", round(p99[0], 3), "warm_P99_ms", round(np.median(p99[1:]), 3))
    x = tensor(np.ones((2, 64), dtype="f"))
    w = tensor(np.float32(.75))
    np.testing.assert_allclose(fn(x, w, x).numpy(), 1/(1+np.exp(-1.75)), rtol=1e-6)
    assert (fn.body_calls, fn.compilations) == (2, 2)
    changed_width = tensor(np.ones((3, 32), dtype="f"))
    np.testing.assert_allclose(fn(changed_width, w, w).numpy(), 1/(1+np.exp(-1.5)), rtol=1e-6)
    assert (fn.body_calls, fn.compilations) == (3, 2)
    assert fn(tensor(np.empty((0, 64), dtype="f")), w, w).shape == (0, 64)
    try:
        fn(x, w, tensor(np.ones((1, 64), dtype="f")))
    except ValueError as err:
        assert "batch" in str(err)
    else:
        raise AssertionError("mismatching batches accepted")
    print("vector bias recompiles; new width retraces but shares code; empty/mismatch checked")


if __name__ == "__main__":
    main()
