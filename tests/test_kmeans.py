import unittest

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

from pygkernels.cluster import KKMeans, KKMeans_iterative
from pygkernels.cluster import _kkmeans_pytorch as backend

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def two_blobs(n=20, distance=10.0, seed=0):
    """Points on a plane, so that everything about a partition can be computed directly"""
    rng = np.random.RandomState(seed)
    X = np.concatenate([rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) + distance])
    return X, X @ X.T, np.repeat([0, 1], n)


def sse(X, labels):
    """Sum of squared distances from the points to the centroid of their own cluster"""
    return sum(np.sum((X[labels == c] - X[labels == c].mean(axis=0)) ** 2) for c in set(labels))


class TestInertia(unittest.TestCase):
    @staticmethod
    def _inertia(K, labels):
        h = np.array([(labels == c) / np.sum(labels == c) for c in range(labels.max() + 1)])
        K, h, labels = torch.from_numpy(K).float(), torch.from_numpy(h).float(), torch.from_numpy(labels)
        return backend._inertia(h, torch.eye(len(K)), K, labels).item()

    def test_equals_sum_of_squares(self):
        X, K, labels = two_blobs()
        random_labels = np.random.RandomState(1).permutation(labels)
        self.assertAlmostEqual(self._inertia(K, labels) / sse(X, labels), 1, places=4)
        self.assertAlmostEqual(self._inertia(K, random_labels) / sse(X, random_labels), 1, places=4)


class TestKMeansPlusPlus(unittest.TestCase):
    def _second_centroid_frequencies(self, X, n_trials=20000):
        """How often every node is chosen as the second centroid, given that node 0 is the first"""
        counts = np.zeros(len(X))
        random_state = np.random.RandomState(0)
        for _ in range(n_trials):
            first, second = backend.kmeanspp(X @ X.T, 2, random_state, device="cpu").argmax(axis=1)
            counts[second] += first == 0
        return counts / counts.sum()

    def test_unchosen_centroids_do_not_count(self):
        # the last point is at the origin: distances to it have nothing to do with chosen centroids
        X = np.array([[1.0], [2.0], [3.0], [0.0]])
        self.assertGreater(self._second_centroid_frequencies(X, 2000)[3], 0)

    def test_probability_is_squared_distance(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        expected = X[:, 0] ** 2 / np.sum(X**2)
        np.testing.assert_allclose(self._second_centroid_frequencies(X), expected, atol=0.02)


class TestIterative(unittest.TestCase):
    def test_returns_labels(self):
        _, K, labels = two_blobs()
        for device in DEVICES:
            result = KKMeans_iterative(n_clusters=2, device=device, init_measure="inertia").predict(K)
            self.assertEqual(len(set(zip(result, labels))), 2)

    def test_stops_in_local_optimum(self):
        """No move of a single node makes the sum of squares smaller"""
        for seed in range(10):
            X = np.random.RandomState(seed).normal(size=(30, 2))
            labels = KKMeans_iterative(
                n_clusters=4, n_init=1, init="all", init_measure="inertia", device="cpu", random_state=seed
            ).predict(X @ X.T)
            best = sse(X, labels)
            for node in range(len(X)):
                for cluster in range(4):
                    moved = labels.copy()
                    moved[node] = cluster
                    if len(set(moved)) == 4:
                        self.assertGreater(sse(X, moved), best - 1e-4)


class TestFailedRuns(unittest.TestCase):
    class Scripted(KKMeans):
        """Returns prepared results instead of clustering"""

        def _predict_once(self, K, init, random_state, A=None):
            return self.results.pop(0)

    def test_failed_trial_is_not_chosen(self):
        good, bad = np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])
        estimator = self.Scripted(n_clusters=2, n_init=2, max_rerun=2, init_measure="inertia", device="cpu")
        estimator.results = [(bad, 1.0, None, False), (bad, 1.0, None, False), (good, 5.0, None, True)]
        self.assertEqual(estimator.predict(np.eye(4)).tolist(), good.tolist())
        estimator.results = [(bad, 1.0, None, False), (bad, 1.0, None, False), (good, 5.0, None, True)]
        self.assertEqual([x["success"] for x in estimator.predict(np.eye(4), explicit=True)], [False, True])

    def test_one_cluster_is_a_failure(self):
        """All nodes in cluster 0 after the first step looked like convergence"""
        h = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
        labels, _, _, success = backend.predict(np.eye(4), h, 100, None, device="cpu")
        self.assertEqual(labels.tolist(), [0, 0, 0, 0])
        self.assertFalse(success)

    def test_warning_if_all_trials_failed(self):
        with self.assertWarns(ConvergenceWarning):
            KKMeans(n_clusters=2, init_measure="inertia", device="cpu").predict(np.ones((4, 4)))

    def test_wrong_input(self):
        estimator = KKMeans(n_clusters=2, device="cpu")
        A = np.ones((4, 4)) - np.eye(4)
        for value in (np.nan, np.inf, -np.inf):
            K = np.eye(4)
            K[0, 1] = K[1, 0] = value
            with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                estimator.predict(K, A=A)
        with self.assertRaisesRegex(ValueError, "adjacency matrix"):
            estimator.predict(np.eye(4))
        self.assertEqual(len(estimator.fit(np.eye(4), A=A).labels_), 4)
        self.assertEqual(len(estimator.fit_predict(np.eye(4), A=A)), 4)


class TestRandomState(unittest.TestCase):
    def setUp(self):
        self.K = two_blobs(distance=1.0)[1]

    def _labels(self, estimator_class, init, random_state):
        estimator = estimator_class(
            n_clusters=5, n_init=1, init=init, init_measure="inertia", device="cpu", random_state=random_state
        )
        return estimator.predict(self.K).tolist()

    def test_global_state_is_not_touched(self):
        for estimator_class in (KKMeans, KKMeans_iterative):
            for init in ("one", "all", "k-means++"):
                np.random.seed(0)
                expected = np.random.random()
                np.random.seed(0)
                labels = self._labels(estimator_class, init, 42)
                self.assertEqual(np.random.random(), expected)
                self.assertEqual(self._labels(estimator_class, init, 42), labels)

    def test_none(self):
        results = [self._labels(KKMeans, "one", None) for _ in range(5)]
        self.assertGreater(len(set(map(tuple, results))), 1)


class TestPrecision(unittest.TestCase):
    """Clustering works in float32; what does not change the distances should not change the result"""

    def _check(self, transform):
        X, K, labels = two_blobs(distance=3.0)
        for estimator_class in (KKMeans, KKMeans_iterative):
            for init in ("one", "all", "k-means++"):
                estimator = estimator_class(2, n_init=3, init=init, init_measure="inertia", device="cpu")
                expected, result = estimator.predict(K, explicit=True), estimator.predict(transform(K), explicit=True)
                for x, y in zip(expected, result):
                    self.assertEqual(x["labels"].tolist(), y["labels"].tolist())
                    self.assertAlmostEqual(x["inertia"] / sse(X, x["labels"]), 1, places=4)

    def test_big_constant(self):
        self._check(lambda K: K + 1e8)

    def test_big_rows_and_columns(self):
        shift = 1e7 * np.random.RandomState(0).random_sample((40, 1))
        self._check(lambda K: K + shift + shift.T)

    def test_big_values(self):
        self._check(lambda K: K * 1e40)

    def test_not_symmetric(self):
        noise = np.random.RandomState(0).normal(size=(40, 40))
        self._check(lambda K: K + noise - noise.T)


if __name__ == "__main__":
    unittest.main()
