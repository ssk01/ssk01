"""Small deterministic models using the teaching framework's eager tensors and tape."""
import numpy as np

from frontend import tensor
from tape import GradientTape
from ops import absolute, dense, objective, tanh


def value(x):
    return tensor(np.asarray(x, dtype=np.float32))


class Network:
    def __init__(self, widths, *, seed=7, activation=tanh, init="xavier"):
        rng = np.random.default_rng(seed)
        self.params = []
        for n, m in zip(widths, widths[1:]):
            if init == "xavier":
                limit = np.sqrt(6 / (n + m))
                w = rng.uniform(-limit, limit, (n, m))
            elif init in ("zeros", "ones"):
                w = np.full((n, m), float(init == "ones"))
            else:
                w = rng.normal(0, float(init), (n, m))
            self.params.extend((value(w), value(np.zeros(m))))
        self.activation = activation

    def __call__(self, x):
        for i in range(0, len(self.params), 2):
            x = dense(x, self.params[i], self.params[i + 1])
            if i + 2 < len(self.params):
                x = self.activation(x)
        return x

    def predict(self, x):
        return self(value(x)).numpy()

    def accuracy(self, x, labels, threshold=0):
        return float(np.mean((self.predict(x) >= threshold) == labels))

    def weights(self):
        return [p.numpy() for p in self.params[::2]]


class TiedClassifier(Network):
    def __init__(self, depth, seed=7):
        super().__init__([1, 10, 10, 2], seed=seed)
        self.depth = depth

    def __call__(self, x):
        projection, bias, shared, offset, head, intercept = self.params
        h = dense(x, projection, bias)
        for _ in range(self.depth):
            h = tanh(dense(h, shared, offset))
        logits = dense(h, head, intercept)
        # Binary cross entropy on z1-z0 equals two-class softmax cross entropy.
        return dense(logits, value([[-1], [1]]), value([0]))


class Adam:
    def __init__(self, model, lr):
        self.model = model
        self.lr = lr
        self.steps = 0
        self.first = [np.zeros(p.shape, np.float32) for p in model.params]
        self.second = [np.zeros_like(m) for m in self.first]

    def step(self, x, labels, loss="cross_entropy", penalty=None):
        params = self.model.params
        with GradientTape() as tape:
            tape.watch(*params)
            cost = objective(self.model(x), labels, loss)
            if penalty:
                kind, strength = penalty
                for w in params[::2]:
                    term = absolute(w) if kind == "L1" else w.square()
                    cost = cost + strength * term.mean()
        grads = tape.gradient(cost, params)
        self.steps += 1
        for i, (p, grad) in enumerate(zip(params, grads, strict=True)):
            g = grad.numpy()
            self.first[i] = .9 * self.first[i] + .1 * g
            self.second[i] = .999 * self.second[i] + .001 * g*g
            mean = self.first[i] / (1 - .9 ** self.steps)
            variance = self.second[i] / (1 - .999 ** self.steps)
            params[i] = value(p.numpy() - self.lr * mean / (np.sqrt(variance) + 1e-8))
        return cost.numpy().item()


def fit(model, x, labels, steps=100, lr=.02, loss="cross_entropy", penalty=None):
    optimizer = Adam(model, lr)
    x, labels = value(x), value(labels)
    for _ in range(steps):
        cost = optimizer.step(x, labels, loss, penalty)
        if not np.isfinite(cost):
            raise FloatingPointError("non-finite training loss")
    return model


def gaussian(n, dims=12, *, seed, signal=None, noise=1.0, positives=None):
    """Independent draws with shared covariance and a controlled class count."""
    rng = np.random.default_rng(seed)
    labels = (rng.permutation(n) < (n // 2 if positives is None else positives))
    if signal is None:
        signal = np.ones(dims)
    x = rng.normal(0, noise, (n, dims)) + (labels[:, None] - .5) * signal
    return x.astype(np.float32), labels[:, None].astype(np.float32)
