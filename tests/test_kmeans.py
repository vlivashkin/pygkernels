import unittest

import numpy as np
import torch

from pygkernels.cluster import _kkmeans_pytorch as backend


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
        for seed in range(n_trials):
            np.random.seed(seed)
            first, second = backend.kmeanspp(X @ X.T, 2, device="cpu").argmax(axis=1)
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


if __name__ == "__main__":
    unittest.main()
