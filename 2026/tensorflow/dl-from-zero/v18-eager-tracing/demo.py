from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from frontend import Function, tensor, _native


def score(x, weight, bias):
    return (x * weight + bias).sigmoid()


@Function
def model(x, weight, bias):
    scores = score(x, weight, bias)
    return scores, scores.mean()


def check(result, expected):
    if not isinstance(result, tuple):
        result, expected = (result,), (expected,)
    assert len(result) == len(expected)
    for actual, ref in zip(result, expected):
        a = actual.numpy()
        assert a.shape == np.shape(ref)
        np.testing.assert_allclose(a, ref, atol=3e-5, rtol=3e-5)


def all_ops():
    @Function
    def fn(x, y):
        return x+y, x-y, x*y, x.square(), x.sigmoid(), x.mean(), x.sum()
    x = np.array([[-1.5, .25], [0, 1.75]], dtype="f")
    y = np.float32(.5)
    args = tensor(x), tensor(y)
    expected = x+y, x-y, x*y, x*x, 1/(1+np.exp(-x)), x.mean(), x.sum()
    for run in (fn.eager, lambda *a: fn(*a, fuse=False), fn):
        check(run(*args), expected)

    @Function
    def shared(x):
        saved = (x + 3).square()
        return saved - 2, 4 * saved
    for fuse in (False, True):
        check(shared(tensor(x), fuse=fuse), ((x+3)**2 - 2, 4*(x+3)**2))
    print("shared branch plan:")
    print(next(iter(shared.cache.values())).plan(True).describe(), end="")

    @Function
    def branch(x):
        return x.square() if x.sum() > 0 else x
    check(branch.eager(tensor(x)), x*x)
    check(branch.eager(tensor(-x)), -x)
    expect_error(lambda: branch(tensor(x)), "symbolic")
    for run in (fn.eager, fn):
        expect_error(lambda: run(tensor(x), tensor(x.ravel())), "shape")
    expect_error(lambda: tensor(x.astype("d")), "float32")
    empty = tensor(np.empty((0, 2), dtype="f"))
    @Function
    def summed(x):
        return (1+x).square().sum()
    for run in (summed.eager, summed):
        check(run(empty), np.float32(0))
    for run in (lambda: empty.mean(), lambda: Function(lambda a: a.mean())(empty)):
        expect_error(run, "empty")


def expect_error(fn, text):
    try:
        fn()
    except (RuntimeError, ValueError, TypeError) as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError("missing error: " + text)


def main():
    all_ops()
    rng = np.random.default_rng(18)
    # Same signature A gets fresh inputs each time. B even has a different rank.
    old = None
    with patch.object(model, "eager", wraps=model.eager) as python_body:
        for i, shape in enumerate(((16384,), (16384,), (16, 32), (16384,))):
            x = rng.normal(size=shape).astype("f")
            w = rng.normal(size=shape).astype("f")
            b = np.float32(i / 4)
            args = tensor(x), tensor(w), tensor(b)
            s = 1 / (1 + np.exp(-(x*w+b)))
            ref = s, s.mean()
            result = model(*args)
            check(result, ref)
            if i == 1:
                assert not np.array_equal(result[0].numpy(), old)
            old = result[0].numpy()
        assert python_body.call_count == 2
    assert (len(model.cache), model.hits) == (2, 2)
    print("A,A,B,A traces", len(model.cache), "hits", model.hits,
          "fused kernels compiled", sum(t.plan(True).compiled for t in model.cache.values()))
    trace = next(iter(model.cache.values()))
    print("model graph:")
    print(trace.graph.describe(), end="")
    for fuse in (False, True):
        plan = trace.plan(fuse)
        print("fused" if fuse else "plain", "plan:")
        print(plan.describe(), end="")
    print("signature A cold_trace_us", round(trace.trace_ns / 1000, 3),
          "plain_plan_us", round(trace.build_ns[False] / 1000, 3),
          "fusion_plan_including_compile_ms", round(trace.build_ns[True] / 1e6, 3))

    runners = (model.eager, lambda *a: model(*a, fuse=False), model)
    with patch.object(_native, "eager", wraps=_native.eager) as counter:
        check(model.eager(*args), ref)
        eager_calls = counter.call_count
    samples = [[], [], []]
    for i in range(65):
        for j in ((i+k) % 3 for k in range(3)):
            start = perf_counter_ns()
            result = runners[j](*args)
            elapsed = perf_counter_ns() - start
            if i < 4:
                check(result, ref)
            else:
                samples[j].append(elapsed / 1000)
    calls = eager_calls, trace.plan(False).dispatches, trace.plan(True).dispatches
    assert calls == (4, 4, 2)
    for name, times, count in zip(("eager", "plain", "fused"), samples, calls):
        print(name, "median_us", round(median(times), 3), "kernel dispatches", count)


if __name__ == "__main__":
    main()
