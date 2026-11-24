"""A v22 tape record can hold a pure function and its explicit tensor inputs."""
from contextvars import ContextVar

from frontend import Value, as_value
from recording import active, record
from tape import GradientTape as BaseTape, rule

replaying = ContextVar("replaying_forward", default=False)


def checkpoint(fn, *inputs):
    outer = active.get()
    if outer is None or not any(x in outer.tracked for x in inputs):
        return fn(*inputs)
    if not isinstance(outer, GradientTape):
        raise TypeError("use the recomputation-aware GradientTape")
    if any(not isinstance(x, Value) or x.native is None for x in inputs):
        raise TypeError("checkpoint inputs must be eager tensors")
    token = active.set(None)
    try:
        y = fn(*inputs)
    finally:
        active.reset(token)
    if not isinstance(y, Value) or y.native is None:
        raise TypeError("checkpoint must return one eager tensor")
    # Give the boundary its own identity even if fn simply returned an input.
    output = Value(y.shape, native=y.native)
    record(fn, inputs, output)
    return output


def replay(fn, inputs, watched, dy):
    # Distinct argument identities also handle checkpoint(fn, x, x).
    args = tuple(Value(x.shape, native=x.native) for x in inputs)
    with GradientTape() as local:
        local.watch(*(x for x, need in zip(args, watched) if need))
        token = replaying.set(True)
        try:
            y = fn(*args)
        finally:
            replaying.reset(token)
    return local.backward(y, args, dy)


class GradientTape(BaseTape):
    def gradient(self, loss, sources):
        if not isinstance(loss, Value) or loss.native is None or loss.shape:
            raise ValueError("gradient requires a scalar eager loss")
        return self.backward(loss, sources, as_value(1.))

    def backward(self, target, sources, seed):
        if self.state != "ready" or active.get() is not None:
            raise RuntimeError("use a completed, unused tape")
        if target.shape != seed.shape:
            raise ValueError("upstream gradient shape mismatch")
        self.state = "used"
        single = isinstance(sources, Value)
        requested = (sources,) if single else tuple(sources)
        keep = set(requested)
        grads = {target: seed} if target in self.tracked else {}
        self.tracked.clear()
        try:
            while self.records:
                op, args, y, watched = self.records.pop()
                if y not in grads:
                    continue
                dy = grads[y] if y in keep else grads.pop(y)
                if callable(op):
                    parts = replay(op, args, watched, dy)
                else:
                    local = rule(op, tuple(not x.shape for x in args))
                    native = local.apply([x.native for x in args], y.native, dy.native)
                    parts = [Value(tuple(v.shape), native=v) for v in native]
                for x, part, need in zip(args, parts, watched, strict=True):
                    if need and part is not None:
                        grads[x] = grads[x] + part if x in grads else part
            return grads.get(sources) if single else tuple(grads.get(x) for x in requested)
        finally:
            self.records.clear()
