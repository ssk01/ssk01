"""The Python trace key and the native code key have independent lifetimes."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v18-eager-tracing"))
from frontend import Value, tensor, _native


class Function:
    def __init__(self, body, policy):
        if policy not in ("exact", "shared", "dynamic"):
            raise ValueError("unknown cache policy")
        self.body, self.policy = body, policy
        self.plans = {}
        self.shared = _native.CodeCache()
        self.body_calls = 0

    @property
    def compilations(self):
        return sum(c.size for c in {c for _, c in self.plans.values()})

    def __call__(self, *args):
        if any(not isinstance(a, Value) or a.native is None for a in args):
            raise TypeError("expected concrete float32 inputs")
        dynamic = self.policy == "dynamic"
        if dynamic and len({a.shape[0] for a in args if a.shape}) > 1:
            raise ValueError("batch dimensions disagree")
        signature = tuple((None,) + a.shape[1:] if dynamic and a.shape else a.shape
                          for a in args)
        if signature not in self.plans:
            graph = _native.TraceGraph()
            inputs = []
            for shape in signature:
                # v9 needs a concrete placeholder. The Python body sees None.
                exemplar = tuple(1 if d is None else d for d in shape)
                inputs.append(Value(shape, graph=graph, node=graph.input(exemplar)))
            self.body_calls += 1
            out = self.body(*inputs)
            if not isinstance(out, Value) or out.graph is not graph:
                raise ValueError("the model must return one traced tensor")
            code = _native.CodeCache() if self.policy == "exact" else self.shared
            self.plans[signature] = _native.Executable(graph, [out.node], True, code, dynamic), code
        plan, _ = self.plans[signature]
        result, = plan.run([a.native for a in args])
        return Value(tuple(result.shape), native=result)
