"""Compare saved activations, actual replay work, gradients and training-step time."""
from contextlib import contextmanager
from math import prod
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch
import weakref

import numpy as np
import frontend
from frontend import as_value, tensor
from tape import GradientTape as OriginalTape
from recompute import GradientTape, checkpoint, replaying

DEPTH = 16
RATE = .025


def layers(x, *params):
    for w, b in zip(params[::2], params[1::2], strict=True):
        x = x + (x*w+b).sigmoid()*.125
    return x


def train_step(x, params, span, tape_type=GradientTape, meter=None):
    with tape_type() as tape:
        tape.watch(x, *params)
        y = x
        for i in range(0, DEPTH, span or DEPTH):
            chunk = params[2*i:2*(i+(span or DEPTH))]
            y = checkpoint(layers, y, *chunk) if span else layers(y, *chunk)
        loss = y.square().mean()
    del y
    if meter:
        meter.after_forward = meter.live
        meter.forward_done = True
    dx, *dp = tape.gradient(loss, (x,*params))
    updated = [p - RATE*g for p, g in zip(params,dp,strict=True)]
    return loss, dx, dp, updated


class ActivationMeter:
    """Track forward tensor storage lifetime, independently of the tape's record list."""
    def __init__(self):
        self.live = self.peak = self.after_forward = 0
        self.original_ops = self.replayed_ops = 0
        self.forward_done = False

    def freed(self, size):
        self.live -= size

    @contextmanager
    def observe(self):
        apply = frontend.apply
        def measured(op, *args):
            y = apply(op,*args)
            if replaying.get() or not self.forward_done:
                if replaying.get():
                    self.replayed_ops += 1
                else:
                    self.original_ops += 1
                size = 4 * prod(y.shape)
                self.live += size
                self.peak = max(self.peak, self.live)
                weakref.finalize(y.native, self.freed, size)
            return y
        with patch.object(frontend, "apply", measured):
            yield


def reference(initial, p):
    x = initial.astype("d")
    states = []
    for w,b in zip(p[::2],p[1::2]):
        s = 1/(1+np.exp(-(x*w+b)))
        states.append((x,s,w))
        x = x + .125*s
    loss = np.mean(x*x)
    grad = 2*x/x.size
    params = []
    for prev,s,w in reversed(states):
        local = grad * .125 * s * (1-s)
        params.extend([np.sum(local), np.sum(local*prev)])
        grad = grad + local*w
    return loss, grad, list(reversed(params))


def check_boundaries():
    x, unused = as_value(3.), as_value(4.)
    with GradientTape() as tape:
        tape.watch(x,unused)
        copies = checkpoint(lambda a,b:a*b, x,x)
        y = checkpoint(lambda a:a, copies) + copies
    dx, missing = tape.gradient(y,(x,unused))
    assert dx.numpy().item() == 12 and missing is None
    with GradientTape() as tape:
        tape.watch(x)
        try:
            checkpoint(lambda _: 1/0, x)
        except ZeroDivisionError:
            pass
        y = x.square()
    assert tape.gradient(y,x).numpy().item() == 6


def main():
    check_boundaries()
    rng = np.random.default_rng(24)
    data = rng.uniform(-1,1,(128,128)).astype("f")
    p = rng.uniform(-.3,.3, 2*DEPTH).astype("f")
    x, params = tensor(data), tuple(map(tensor,p))
    want_loss, want_dx, want_dp = reference(data,p)
    want_new = p - RATE*np.array(want_dp)
    def verify(result):
        loss, dx, dp, new = result
        np.testing.assert_allclose(loss.numpy(), want_loss, rtol=2e-5)
        np.testing.assert_allclose(dx.numpy(), want_dx, atol=2e-8,rtol=1e-5)
        np.testing.assert_allclose([a.numpy().item() for a in dp], want_dp, atol=3e-6,rtol=2e-5)
        np.testing.assert_allclose([a.numpy().item() for a in new],want_new,atol=2e-7)
    old = train_step(x, params, 0, OriginalTape)
    verify(old)
    meters, times = {}, {span: [] for span in (0,2,4)}
    for span in times:
        m = meters[span] = ActivationMeter()
        with m.observe():
            result = train_step(x, params, span, meter=m)
        verify(result)
        # Match the original v22 tape for every saved FP32 result.
        for a,b in zip((result[0], result[1], *result[2], *result[3]),
                       (old[0], old[1], *old[2], *old[3]), strict=True):
            np.testing.assert_array_equal(a.numpy(),b.numpy())
        assert m.original_ops == DEPTH*5 + 2 and m.replayed_ops == (DEPTH*5 if span else 0)
        del result, a, b
        assert m.live == 0
    assert meters[4].after_forward < meters[2].after_forward < meters[0].after_forward
    assert max(meters[2].peak, meters[4].peak) < meters[0].peak
    for i in range(14):
        for span in rng.permutation([0,2,4]):
            start = perf_counter_ns()
            train_step(x,params,int(span))
            elapsed = perf_counter_ns()-start
            if i>=3:
                times[span].append(elapsed/1e6)
    print("verified loss, dx, 32 parameter gradients and SGD updates against v22 and FP64")
    print("span after_forward_MiB peak_live_forward_values_MiB original_ops replay_ops SGD_median_ms")
    for span, m in meters.items():
        print(span or "all_saved", f"{m.after_forward/2**20:.3f}", f"{m.peak/2**20:.3f}",
              m.original_ops, m.replayed_ops, f"{median(times[span]):.3f}")


if __name__ == "__main__":
    main()
