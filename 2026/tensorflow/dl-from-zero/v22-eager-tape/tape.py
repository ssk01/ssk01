"""First-order eager reverse mode. Tensor handles identify values, including scalar ones."""
from functools import lru_cache

from frontend import Value, as_value as tensor
from recording import active
import _rules


@lru_cache(maxsize=None)
def rule(op, scalars):
    return _rules.Rule(op, scalars)


class GradientTape:
    def __init__(self):
        self.records = []
        self.tracked = set()
        self.state = "new"

    def __enter__(self):
        if self.state != "new" or active.get() is not None:
            raise RuntimeError("enter a fresh, non-nested tape")
        self.token = active.set(self)
        self.state = "recording"
        return self

    def watch(self, *values):
        if self.state != "recording" or any(not isinstance(v, Value) or v.native is None for v in values):
            raise ValueError("watch concrete tensors while recording")
        self.tracked.update(values)

    def __exit__(self, error, exc, tb):
        active.reset(self.token)
        self.state = "ready" if error is None else "used"
        if error is not None:
            self.records.clear()
            self.tracked.clear()

    def gradient(self, loss, sources):
        if self.state != "ready" or active.get() is not None:
            raise RuntimeError("gradient requires a completed, unused tape")
        if not isinstance(loss, Value) or loss.native is None or loss.shape:
            raise ValueError("gradient requires a scalar loss")
        self.state = "used"
        grads = {loss: tensor(1.)} if loss in self.tracked else {}
        try:
            for op, args, y, watched in reversed(self.records):
                if y not in grads:
                    continue
                # Named built-ins use v9. An eager extension may record its own
                # local rule with the same apply(inputs, output, seed) contract.
                backward = op
                if isinstance(op, str):
                    backward = rule(op, tuple(not a.shape for a in args))
                parts = backward.apply([a.native for a in args], y.native, grads[y].native)
                for a, part, needs_grad in zip(args, parts, watched, strict=True):
                    if needs_grad:
                        contribution = Value(tuple(part.shape), native=part)
                        grads[a] = grads[a] + contribution if a in grads else contribution
            if isinstance(sources, Value):
                return grads.get(sources)
            return tuple(grads.get(v) for v in sources)
        finally:
            self.records.clear()
            self.tracked.clear()
