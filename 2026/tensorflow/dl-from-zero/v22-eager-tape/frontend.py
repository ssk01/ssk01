"""One Python expression, two meanings: execute now or append a graph node."""
from dataclasses import dataclass, field
from time import perf_counter_ns

import numpy as np
import _native
from recording import active, record


def tensor(array):
    native = _native.Tensor(np.asarray(array))
    return Value(tuple(native.shape), native=native)


def as_value(x):
    if isinstance(x, Value):
        return x
    if isinstance(x, (int, float)):
        return tensor(np.float32(x))
    return tensor(x)


class Value:
    def __init__(self, shape, native=None, graph=None, node=None):
        self.shape, self.native, self.graph, self.node = shape, native, graph, node

    def numpy(self):
        if self.graph is not None:
            raise TypeError("symbolic tensor has no runtime value during tracing")
        return self.native.numpy()

    def __bool__(self):
        if self.graph is not None:
            raise TypeError("Python branch depends on a symbolic tensor value")
        if self.shape:
            raise ValueError("Python branch requires a scalar")
        return bool(self.numpy().item())

    def __gt__(self, other):
        # A host-language comparison, useful for demonstrating a Python branch.
        if self.graph is not None or as_value(other).graph is not None:
            raise TypeError("Python comparison depends on a symbolic tensor value")
        return self.numpy() > as_value(other).numpy()

    def __add__(self, other): return apply("add", self, other)
    def __sub__(self, other): return apply("sub", self, other)
    def __mul__(self, other): return apply("mul", self, other)
    def __radd__(self, other): return apply("add", other, self)
    def __rsub__(self, other): return apply("sub", other, self)
    def __rmul__(self, other): return apply("mul", other, self)
    def square(self): return apply("square", self)
    def sigmoid(self): return apply("sigmoid", self)
    def mean(self): return apply("mean", self)
    def sum(self): return apply("sum", self)


def apply(op, *args):
    values = [as_value(a) for a in args]
    graph = next((v.graph for v in values if v.graph is not None), None)
    if graph is None:
        rhs = values[1].native if len(values) == 2 else None
        out = _native.eager(op, values[0].native, rhs)
        result = Value(tuple(out.shape), native=out)
        record(op, values, result)
        return result
    if any(v.graph is not None and v.graph is not graph for v in values):
        raise ValueError("cannot mix values from different traces")
    shapes = {v.shape for v in values if v.shape}
    if len(shapes) > 1:
        raise ValueError("expected equal shapes or rank-zero scalar")
    if op == "mean" and 0 in values[0].shape:
        raise ValueError("mean of empty tensor")
    shape = () if op in ("mean", "sum") else next(iter(shapes), ())
    ids = [v.node if v.graph is graph else graph.constant(v.native) for v in values]
    return Value(shape, graph=graph, node=graph.op(op, ids))


@dataclass
class Trace:
    graph: object
    fetches: list
    sequence: bool
    trace_ns: int
    plans: dict = field(default_factory=dict)
    build_ns: dict = field(default_factory=dict)

    def plan(self, fuse):
        if fuse not in self.plans:
            start = perf_counter_ns()
            self.plans[fuse] = _native.Executable(self.graph, self.fetches, fuse)
            self.build_ns[fuse] = perf_counter_ns() - start
        return self.plans[fuse]


class Function:
    def __init__(self, fn):
        self.eager = fn
        self.cache = {}
        self.hits = 0

    def trace(self, args):
        if any(not isinstance(a, Value) or a.native is None for a in args):
            raise TypeError("expected concrete FP32 tensor arguments")
        signature = tuple(("float32", arg.shape) for arg in args)
        if signature in self.cache:
            self.hits += 1
            return self.cache[signature]
        start = perf_counter_ns()
        graph = _native.TraceGraph()
        inputs = [Value(a.shape, graph=graph, node=graph.input(a.shape)) for a in args]
        result = self.eager(*inputs)
        sequence = isinstance(result, tuple)
        values = result if sequence else (result,)
        if not values or any(not isinstance(v, Value) for v in values):
            raise TypeError("return a tensor or a nonempty tuple of tensors")
        if any(v.graph is not None and v.graph is not graph for v in values):
            raise ValueError("output belongs to another trace")
        ids = [v.node if v.graph is graph else graph.constant(v.native) for v in values]
        traced = Trace(graph, ids, sequence, perf_counter_ns() - start)
        self.cache[signature] = traced
        return traced

    def __call__(self, *args, fuse=True):
        tape = active.get()
        if tape is not None and any(a in tape.tracked for a in args):
            raise ValueError('use function.eager for operations recorded by GradientTape')
        traced = self.trace(args)
        outputs = traced.plan(fuse).run([v.native for v in args])
        values = tuple(Value(tuple(t.shape), native=t) for t in outputs)
        return values if traced.sequence else values[0]
