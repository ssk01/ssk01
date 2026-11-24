"""Missing eager kernels for this lab. v22 owns recording and reverse traversal."""
import numpy as np

from frontend import tensor
from recording import record


class Primitive:
    def __init__(self, forward, backward):
        self.forward = forward
        self.backward = backward

    def __call__(self, *args):
        y = tensor(self.forward(*(a.numpy() for a in args)))
        record(self, args, y)
        return y

    def apply(self, inputs, output, seed):
        parts = self.backward(*(a.numpy() for a in inputs), output.numpy(), seed.numpy())
        return [tensor(part).native for part in parts]


def affine(x, w, b):
    """[batch, in] @ [in, out] + [out]."""
    if x.ndim != 2 or w.ndim != 2 or b.shape != (w.shape[1],):
        raise ValueError("dense expects a feature matrix, weight matrix and output bias vector")
    return x @ w + b


# Each row contributes to the same bias.
dense = Primitive(affine,
                  lambda x, w, b, y, dy: (dy @ w.T, x.T @ dy, dy.sum(axis=0)))


def elementwise(fn, slope):
    return Primitive(fn, lambda x, y, dy: (dy * slope(x, y),))


relu = elementwise(lambda x: np.maximum(x, 0), lambda x, y: x > 0)
tanh = elementwise(np.tanh, lambda x, y: 1 - y*y)
sine = elementwise(np.sin, lambda x, y: np.cos(x))
sign = elementwise(np.sign, lambda x, y: np.zeros_like(x))
absolute = elementwise(np.abs, lambda x, y: np.sign(x))
softplus = elementwise(lambda x: np.logaddexp(np.float32(0), x),
                       lambda x, y: np.exp(-np.logaddexp(np.float32(0), -x)))


def objective(score, labels, kind):
    if kind == "cross_entropy":
        return (softplus(score) - labels * score).mean()
    if kind == "hinge":
        return relu(1.0 - (2.0 * labels - 1.0) * score).mean()
    if kind == "constant":
        return (0.0 * score).mean() + 1.0
    error = score - labels
    if kind == "mae":
        return absolute(error).mean()
    if kind == "mse":
        return error.square().mean()
    if kind == "fourth":
        return error.square().square().mean()
    raise ValueError(f"unknown objective {kind}")
