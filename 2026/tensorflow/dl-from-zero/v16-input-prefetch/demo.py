"""Overlap record decoding with one real SGD step per batch."""
import os
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from queue import Full, Queue
from statistics import median
from threading import Event, Thread
from time import perf_counter
import zlib

import numpy as np

BATCH, WIDTH, BATCHES = 128, 256, 64


def decode(records):
    for first_id, payload in records:
        raw = np.frombuffer(zlib.decompress(payload), dtype=np.uint8).reshape(BATCH, WIDTH)
        features = np.log1p(raw.astype("f")) / np.float32(6)
        yield np.arange(first_id, first_id + BATCH), features


def prefetch(source, capacity=2):
    if capacity < 1:
        raise ValueError("capacity must be positive")
    queue = Queue(maxsize=capacity)
    stop = Event()
    end = object()

    def put(item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.01)
                return True
            except Full:
                continue
        return False

    def produce():
        try:
            for batch in source:
                if not put(batch):
                    return
        except Exception as exc:
            put(exc)
        finally:
            put(end)

    worker = Thread(target=produce)
    worker.start()
    try:
        while True:
            item = queue.get()
            if item is end:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        worker.join()


def train(records, initial, use_prefetch):
    weights = initial.copy()
    order = []
    wait = 0.
    start = perf_counter()
    batches = prefetch(decode(records)) if use_prefetch else decode(records)
    try:
        while True:
            t = perf_counter()
            try:
                ids, x = next(batches)
            except StopIteration:
                break
            wait += perf_counter() - t
            # Multi-output regression, target derived deterministically from input.
            error = x @ weights - x[:, :weights.shape[1]]
            weights -= np.float32(0.001 / len(ids)) * (x.T @ error)
            order.extend(ids)
    finally:
        batches.close()
    return weights, order, wait, perf_counter() - start


def main():
    rng = np.random.default_rng(16)
    records = [(i * BATCH, zlib.compress(rng.integers(0, 32, (BATCH, WIDTH),
                                                      dtype=np.uint8).tobytes(), 1))
               for i in range(BATCHES)]
    initial = rng.normal(0, .02, size=(WIDTH, 128)).astype("f")
    expected, ids, _, _ = train(records, initial, False)
    np.testing.assert_array_equal(ids, np.arange(BATCH * BATCHES))
    metrics = [[], []]
    for trial in range(6):
        for mode in ((0, 1) if trial % 2 else (1, 0)):
            w, order, wait, elapsed = train(records, initial, mode)
            assert order == ids
            np.testing.assert_array_equal(w, expected)
            if trial:
                metrics[mode].append((len(order) / elapsed, wait * 1000))
    for mode, samples in zip(("serial", "prefetch(2)"), metrics):
        rate, wait = map(median, zip(*samples))
        print(mode, "samples/s", round(rate), "input_wait_ms/epoch", round(wait, 3))
    print("verified samples/epoch", len(ids), "final weights equal")
    # Producer failures reach the reader; a consumer can also leave mid-epoch.
    it = prefetch(decode(records), capacity=1)
    next(it)
    it.close()
    try:
        list(prefetch(decode([(0, b"invalid zlib")])))
    except zlib.error:
        pass
    else:
        raise AssertionError("decode failure was lost")


if __name__ == "__main__":
    main()
