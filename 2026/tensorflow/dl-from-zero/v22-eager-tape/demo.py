from statistics import median
from time import perf_counter_ns

import numpy as np
from frontend import Function, tensor as fp32
from tape import GradientTape, tensor, rule


def check_shared():
    x, w, b, unused = tensor(np.array([1,2,3], "f")), tensor(2.), tensor(1.), tensor(5.)
    with GradientTape() as tape:
        tape.watch(x, w, b, unused)
        s = x*w
        loss = (s*s + s*b).sum()
    recorded = len(tape.records)
    dx, dw, db, ds, absent = tape.gradient(loss, (x,w,b,s,unused))
    assert absent is None and not tape.records and not tape.tracked
    for actual, expected in ((dx,[10,18,26]),(dw,62),(db,12),(ds,[5,9,13])):
        np.testing.assert_array_equal(actual.numpy(), expected)
    print("shared tape ops", recorded, "dL/ds", ds.numpy().tolist(),
          "dL/dw", dw.numpy().item(), "dL/db", db.numpy().item())
    try:
        tape.gradient(loss,w)
    except RuntimeError:
        pass
    else:
        raise AssertionError("tape unexpectedly reusable")

    with GradientTape() as tape:
        tape.watch(x)
        early = (x*b).sum()
        tape.watch(b)  # watch starts here
        loss = early + (x*b).sum()
    np.testing.assert_array_equal(tape.gradient(loss,b).numpy(), 6)


def loss_fn(x, w, b):
    # One vector participates twice. Its mean broadcasts back into the vector.
    y = (x*w + b).sigmoid()
    return (y-y.mean()).square().sum() + y.mean()


def difference(fn, value):
    value = np.array(value, dtype="d")
    gradient = np.empty_like(value)
    for idx in np.ndindex(value.shape):
        plus, minus = value.copy(), value.copy()
        plus[idx] += 1e-5
        minus[idx] -= 1e-5
        gradient[idx] = (fn(plus)-fn(minus)) / 2e-5
    return gradient


def check_numerically():
    x = np.array([[-1,.4],[.6,1.2]], "f")
    args = [x, np.float32(.6), np.float32(-.15)]
    xs = tuple(map(tensor,args))
    with GradientTape() as tape:
        tape.watch(*xs)
        loss = loss_fn(*xs)
    grads = tape.gradient(loss,xs)
    def independent(values):
        x,w,b = map(lambda a: np.asarray(a, dtype="d"), values)
        y = 1/(1+np.exp(-(x*w+b)))
        return ((y-y.mean())**2).sum()+y.mean()
    errors = []
    for i, grad in enumerate(grads):
        fd = difference(lambda a: independent([*args[:i],a,*args[i+1:]]), args[i])
        np.testing.assert_allclose(grad.numpy(), fd, atol=2e-6, rtol=1e-5)
        errors.append(float(np.max(abs(fd-grad.numpy()))))
    print("seven ops, scalar intermediate broadcast, max finite difference error", max(errors))

    for sign, expected in ((2.,4.), (-2.,3.)):
        v = tensor(sign)
        with GradientTape() as tape:
            tape.watch(v)
            y = v.square() if v.numpy().item()>0 else 3*v
        np.testing.assert_array_equal(tape.gradient(y,v).numpy(),expected)
    @Function
    def function(v):
        return (v.square()+v).mean()
    v = fp32(np.array([1,2], dtype="f"))
    with GradientTape() as tape:
        tape.watch(v)
        out = function.eager(v)
    np.testing.assert_array_equal(tape.gradient(out,v).numpy(), [1.5,2.5])
    # The same model still has the graph execution path outside the tape.
    np.testing.assert_allclose(function(v).numpy(), out.numpy())
    empty = tensor(np.empty(0,"f"))
    with GradientTape() as tape:
        tape.watch(empty)
        zero = empty.sum()
    assert tape.gradient(zero,empty).shape == (0,)


def train():
    features = np.linspace(-1,1,64,dtype="f")
    targets = 2*features-.5
    x, target = tensor(features), tensor(targets)
    w, b = tensor(0.), tensor(0.)
    ref_w, ref_b = 0., 0.
    losses = []
    for _ in range(40):
        with GradientTape() as tape:
            tape.watch(w,b)
            loss = (x*w+b-target).square().mean()
        dw, db = tape.gradient(loss,(w,b))
        residual = features.astype("d")*ref_w + ref_b - targets
        gw, gb = 2*np.mean(residual*features), 2*residual.mean()
        np.testing.assert_allclose([dw.numpy().item(),db.numpy().item()], [gw,gb], atol=2e-6)
        w,b = w-.2*dw, b-.2*db
        ref_w -= .2*gw
        ref_b -= .2*gb
        np.testing.assert_allclose([w.numpy().item(),b.numpy().item()], [ref_w,ref_b], atol=2e-6)
        losses.append(loss.numpy().item())
    final_loss = (x*w+b-target).square().mean().numpy().item()
    assert final_loss < losses[0] * .001
    print("40 SGD updates verified; loss", losses[0], "->", final_loss,
          "parameters", w.numpy().item(), b.numpy().item())


def benchmark():
    x = tensor(np.linspace(-1,1,4096,dtype="f"))
    w,b = tensor(.6),tensor(-.15)
    timings = [[],[],[]]
    def run(mode):
        if mode == 0:
            return loss_fn(x,w,b)
        with GradientTape() as tape:
            tape.watch(w,b)
            loss = loss_fn(x,w,b)
        if mode == 2:
            dw,db = tape.gradient(loss,(w,b))
            return w-.2*dw,b-.2*db
        return loss
    for i in range(65):
        for mode in ((i+j)%3 for j in range(3)):
            start = perf_counter_ns()
            run(mode)
            elapsed = perf_counter_ns()-start
            if i>=4:
                timings[mode].append(elapsed/1000)
    print("4096 elements median_us forward / recorded forward / full SGD step",
          *(round(median(samples),3) for samples in timings))
    print("cached local gradient signatures", rule.cache_info().currsize)


if __name__ == "__main__":
    check_shared()
    check_numerically()
    train()
    benchmark()
