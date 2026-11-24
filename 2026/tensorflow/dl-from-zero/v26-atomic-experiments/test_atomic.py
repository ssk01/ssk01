"""Each numbered test asks the corresponding question in Atomic Experiments."""
import os
import sys
import unittest
from time import perf_counter

import numpy as np
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from ops import absolute, dense, objective, relu, sign, sine, softplus, tanh
from tape import GradientTape
from training import Adam, Network, TiedClassifier, fit, gaussian, value


def classification_data():
    return (*gaussian(400, seed=31), *gaussian(100, seed=32))


def report(label, **metrics):
    print("  " + label + "  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
          flush=True)


class AtomicExperiments(unittest.TestCase):
    def test_01_width(self):
        x = np.linspace(-1, 1, 50)[:, None]
        for name, y in (("sine", np.sin(12*x)), ("polynomial", -2*x**4+x**3+x*x-2*x),
                        ("absolute", np.abs(x))):
            errors = []
            for width in (2, 4, 16):
                model = Network([1, width, 1])
                before = np.mean((model.predict(x) - y)**2)
                fit(model, x, y, steps=1500, loss="mse")
                after = np.mean((model.predict(x) - y)**2)
                report(name, width=width, mse=after)
                self.assertLess(after, before)
                errors.append(after)
            self.assertLess(errors[-1], errors[0])

    def test_02_shared_depth(self):
        x = np.linspace(-1, 1, 16)[:, None]
        labels = (np.arange(16) % 2)[:, None]
        tx, ty = value(x), value(labels)
        for seed in (7, 8, 9):
            for depth in (1, 2, 3):
                with self.subTest(seed=seed, depth=depth):
                    model = TiedClassifier(depth, seed)
                    count = sum(p.numpy().size for p in model.params)
                    self.assertEqual(count, 152)
                    start = objective(model(tx), ty, "cross_entropy").numpy().item()
                    fit(model, x, labels, steps=3000, lr=.005)
                    end = objective(model(tx), ty, "cross_entropy").numpy().item()
                    correct = int(16 * model.accuracy(x, labels))
                    report(f"seed={seed} depth={depth} params={count} correct={correct}/16",
                           initial_loss=start, final_loss=end)
                    self.assertLess(end, start)

    def test_03_sample_count(self):
        signal = 2.0 / np.arange(1, 13)
        x, y = gaussian(512, seed=80, signal=signal)
        test, labels = gaussian(512, seed=81, signal=signal)
        for n in (32, 128, 512):
            results = {}
            for name, widths in (("shallow", [12, 12, 1]), ("deep", [12, 12, 12, 1])):
                model = fit(Network(widths), x[:n], y[:n], steps=60)
                results[name] = model.accuracy(test, labels)
            for name, baseline in (("svm", SVC()), ("forest", RandomForestClassifier(
                    n_estimators=32, random_state=7, n_jobs=1))):
                baseline.fit(x[:n], y[:n, 0])
                results[name] = baseline.score(test, labels[:, 0])
            report(f"n={n}", **results)
            self.assertGreater(min(results.values()), .55)
        self.assertGreater(results["deep"], .72)

    def test_04_imbalance(self):
        signal = np.array([2, 1])
        test, labels = gaussian(300, 2, seed=45, signal=signal)
        for positives in (600, 60, 12):
            x, y = gaussian(1200, 2, seed=44, signal=signal, positives=positives)
            rng = np.random.default_rng(46)
            minority = np.flatnonzero(y[:, 0])
            majority = np.flatnonzero(y[:, 0] == 0)
            # Keep the training budget at 1200 examples in both conditions.
            idx = np.concatenate([rng.choice(majority, 600, replace=False),
                                  rng.choice(minority, 600, replace=positives < 600)])
            scores = []
            for data, targets in ((x, y), (x[idx], y[idx])):
                model = fit(Network([2, 8, 1]), data, targets, steps=90)
                pos = labels[:, 0] == 1
                recall = model.accuracy(test[pos], labels[pos])
                scores.append((model.accuracy(test, labels), recall))
            report(f"positive={positives}/1200", raw_accuracy=scores[0][0],
                   resampled_accuracy=scores[1][0], raw_recall=scores[0][1],
                   resampled_recall=scores[1][1])
        self.assertGreater(scores[1][1], scores[0][1] + .3)
        self.assertGreater(scores[1][0], scores[0][0] + .1)

    def test_05_memorization(self):
        test, true_test = gaussian(256, 6, seed=72)
        rng = np.random.default_rng(73)
        random_test = rng.permutation(true_test)
        for n in (32, 96):
            x, y = gaussian(n, 6, seed=71)
            random_y = rng.permutation(y)
            for label_type, targets, held_out in (("true", y, true_test),
                                                  ("random", random_y, random_test)):
                model = Network([6, 24, 24, 1])
                opt = Adam(model, .02)
                tx, ty = value(x), value(targets)
                first = None
                for step in range(1, 201):
                    opt.step(tx, ty)
                    if first is None and model.accuracy(x, targets) >= .95:
                        first = step
                train_acc = model.accuracy(x, targets)
                test_acc = model.accuracy(test, held_out)
                report(f"{label_type} n={n}", train=train_acc, test=test_acc)
                print(f"    first step at 95% training accuracy: {first}", flush=True)
                if label_type == "random":
                    self.assertGreater(train_acc - test_acc, .2)
                else:
                    self.assertGreater(test_acc, .65)

    def test_06_pca(self):
        rng = np.random.default_rng(62)
        rotation, _ = np.linalg.qr(rng.normal(size=(80, 80)))

        def rotated(n, seed):
            signal, labels = gaussian(n, 10, seed=seed)
            noise = rng.normal(0, .25, (n, 70))
            return np.column_stack((signal, noise)) @ rotation, labels

        x, y = rotated(64, 60)
        test, labels = rotated(256, 61)
        pca = PCA(n_components=10, svd_solver="full").fit(x)
        self.assertEqual(pca.n_samples_, len(x))
        for name, train_x, test_x in (("raw", x, test),
                                      ("pca", pca.transform(x), pca.transform(test))):
            model = fit(Network([train_x.shape[1], 8, 1]), train_x, y, steps=80)
            acc = model.accuracy(test_x, labels)
            report(name, dims=train_x.shape[1], test=acc)
            self.assertGreater(acc, .7)
        self.assertGreater(pca.explained_variance_ratio_.sum(), .65)

    def test_07_activations(self):
        x, y = make_moons(n_samples=200, noise=.08, random_state=15)
        test, labels = make_moons(n_samples=256, noise=.08, random_state=16)
        scores = {}
        for name, fn in (("relu", relu), ("tanh", tanh), ("square", lambda h: h.square()),
                         ("sin", sine), ("sign", sign), ("identity", lambda h: h)):
            model = Network([2, 12, 12, 1], activation=fn)
            initial = model.weights()
            fit(model, x, y[:, None], steps=180, lr=.01)
            if name == "sign":
                for old, new in zip(initial[:-1], model.weights()[:-1], strict=True):
                    np.testing.assert_array_equal(old, new)
            scores[name] = model.accuracy(test, labels[:, None])
            report(name, test=scores[name])
        self.assertGreater(scores["tanh"], scores["identity"] + .05)

    def test_08_batch_size(self):
        x, y, test, labels = classification_data()
        epochs = 4
        for batch in (1, 4, 16, 64, 256, 400):
            model = Network([12, 8, 1])
            optimizer = Adam(model, .01)
            rng = np.random.default_rng(42)
            start = perf_counter()
            for _ in range(epochs):
                order = rng.permutation(len(x))
                for i in range(0, len(x), batch):
                    ids = order[i:i+batch]
                    optimizer.step(value(x[ids]), value(y[ids]))
            elapsed = perf_counter() - start
            acc = model.accuracy(test, labels)
            report(f"batch={batch}", updates=optimizer.steps, test=acc, seconds=elapsed)
            self.assertEqual(optimizer.steps, epochs * ((len(x) + batch - 1)//batch))
            self.assertGreater(acc, .6)

    def test_09_losses(self):
        x, y, test, labels = classification_data()
        for loss in ("cross_entropy", "mae", "mse", "fourth", "hinge", "constant"):
            model = Network([12, 8, 1])
            initial = [p.numpy() for p in model.params]
            fit(model, x, y, loss=loss)
            threshold = .5 if loss in ("mae", "mse", "fourth") else 0
            acc = model.accuracy(test, labels, threshold)
            report(loss, test=acc)
            if loss == "constant":
                for old, new in zip(initial, model.params, strict=True):
                    np.testing.assert_array_equal(old, new.numpy())
            else:
                self.assertGreater(acc, .75)

    def test_10_initialization(self):
        x, y, test, labels = classification_data()
        for init in ("xavier", "zeros", "ones", .01, 1.0):
            model = fit(Network([12, 10, 1], init=init), x, y, steps=100)
            acc = model.accuracy(test, labels)
            report(f"init={init}", test=acc)
            if init == "zeros":
                np.testing.assert_array_equal(model.weights()[0], 0)
                self.assertEqual(acc, .5)
            if init == "xavier":
                self.assertGreater(acc, .8)

    def test_11_layer_updates(self):
        x, y, test, labels = classification_data()
        model = Network([12, 12, 12, 12, 1])
        optimizer = Adam(model, .01)
        tx, ty = value(x), value(y)
        history = []
        for _ in range(100):
            previous = model.weights()
            optimizer.step(tx, ty)
            history.append([np.linalg.norm(now - old)
                            for now, old in zip(model.weights(), previous, strict=True)])
        early, late = np.mean(history[:10], axis=0), np.mean(history[-10:], axis=0)
        for layer, (a, b) in enumerate(zip(early, late, strict=True), 1):
            report(f"layer={layer}", early_update=a, late_update=b)
        self.assertTrue(np.all((early > 0) & (late < early)))
        self.assertGreater(model.accuracy(test, labels), .8)

    def test_12_regularization(self):
        x, y, test, labels = classification_data()
        magnitudes = {}
        for kind, strength in (("none", 0.), ("L1", .1), ("L1", 1.),
                               ("L2", .1), ("L2", 1.)):
            model = Network([12, 12, 8, 1])
            fit(model, x, y, steps=150, penalty=(kind, strength) if strength else None)
            weights = np.concatenate([w.ravel() for w in model.weights()])
            magnitude = np.mean(np.abs(weights))
            magnitudes[kind, strength] = magnitude
            report(f"{kind} weight={strength}", mean_abs=magnitude,
                   near_zero=np.mean(np.abs(weights) < .01), test=model.accuracy(test, labels))
        for kind in ("L1", "L2"):
            self.assertLess(magnitudes[kind, 1.], magnitudes["none", 0.])


class LocalGradients(unittest.TestCase):
    def test_gradients(self):
        # Finite differences use weighted outputs to exercise nonuniform incoming gradients.
        def check(fn, arrays):
            args = [value(a) for a in arrays]
            shape = fn(*args).shape
            seed = value(np.linspace(.2, 1., num=np.prod(shape)).reshape(shape))
            with GradientTape() as tape:
                tape.watch(*args)
                loss = (fn(*args) * seed).sum()
            for i, grad in enumerate(tape.gradient(loss, args)):
                ref = np.empty_like(arrays[i])
                for idx in np.ndindex(ref.shape):
                    plus, minus = [a.copy() for a in arrays], [a.copy() for a in arrays]
                    plus[i][idx] += .002
                    minus[i][idx] -= .002
                    delta = fn(*map(value, plus)).numpy() - fn(*map(value, minus)).numpy()
                    ref[idx] = np.sum(delta * seed.numpy())/.004
                np.testing.assert_allclose(grad.numpy(), ref, atol=2e-4, rtol=.002)

        a = np.array([[-.7, .4], [1.2, -.3]], dtype=np.float32)
        w = np.array([[.3, -.6], [.4, .2]], dtype=np.float32)
        b = np.array([-.2, .1], dtype=np.float32)
        check(dense, [a, np.column_stack((w, b)), np.array([.1, -.3, .5], dtype=np.float32)])
        check(lambda x, w, b: dense(tanh(dense(x, w, b)), w, b), [a, w, b])
        for fn in (relu, tanh, sine, sign, absolute, softplus):
            with self.subTest(primitive=fn.forward.__name__):
                check(fn, [a])


if __name__ == "__main__":
    loader = unittest.TestLoader()
    pattern = os.environ.get("ATOMIC_CASE")
    if pattern:
        loader.testNamePatterns = [f"*test_{pattern}*"]
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    if not suite.countTestCases():
        raise SystemExit(f"No matching test: {pattern}")
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
