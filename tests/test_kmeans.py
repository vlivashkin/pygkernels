import unittest

import numpy as np
import torch

from pygkernels.cluster import _kkmeans_pytorch as backend, KKMeans


class TestKMeans(unittest.TestCase):
    def test_inertia(self):
        """Sum of squared distances from the points to the centroid of their own cluster"""
        X = np.random.RandomState(0).normal(size=(40, 2)) + np.repeat([[0], [10]], 20, axis=0)
        h = np.zeros((2, 40))
        h[0, 0] = h[1, 20] = 1
        labels, inertia, _, _ = backend.predict(X @ X.T, h, 100, None, device="cpu")
        expected = sum(np.sum((X[labels == c] - X[labels == c].mean(axis=0)) ** 2) for c in (0, 1))
        self.assertAlmostEqual(float(inertia) / expected, 1, places=4)

    def test_kmeanspp(self):
        """The next centroid is a point x with probability d(x)^2 / sum d^2, d is the distance to the chosen ones"""
        X = np.array([[1.0], [2.0], [4.0], [0.0]])  # the last one is at the origin
        counts = np.zeros(4)
        for seed in range(20000):
            np.random.seed(seed)
            first, second = backend.kmeanspp(X @ X.T, 2, device="cpu").argmax(axis=1)
            counts[second] += first == 0
        np.testing.assert_allclose(counts / counts.sum(), np.array([0, 1, 9, 1]) / 11, atol=0.02)

    def test_big_constant(self):
        """A constant added to the kernel does not change the distances"""
        X = np.random.RandomState(0).normal(size=(40, 2)) + np.repeat([[0], [3]], 20, axis=0)
        estimator = KKMeans(2, init="any", init_measure="inertia", device="cpu")
        for x, y in zip(estimator.predict(X @ X.T, explicit=True), estimator.predict(X @ X.T + 1e8, explicit=True)):
            self.assertEqual(x["labels"].tolist(), y["labels"].tolist())

    def test_scale(self):
        """The labels do not depend on the scale of the kernel, the inertia is proportional to it"""
        X = np.random.RandomState(0).normal(size=(40, 2)) + np.repeat([[0], [3]], 20, axis=0)
        estimator = KKMeans(2, init="any", init_measure="inertia", device="cpu")
        for scale in (1e-100, 1e100):
            for x, y in zip(estimator.predict(X @ X.T, explicit=True), estimator.predict(X @ X.T * scale, explicit=True)):
                self.assertEqual(x["labels"].tolist(), y["labels"].tolist())
                self.assertAlmostEqual(y["inertia"] / x["inertia"] / scale, 1, places=5)

    def test_one_cluster_is_a_failure(self):
        """All nodes in cluster 0 after the first step looked like convergence"""
        h = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
        self.assertFalse(backend.predict(np.eye(4), h, 100, None, device="cpu")[3])

    def test_failed_trial_is_not_chosen(self):
        good, bad = np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])
        results = [(bad, 1.0, None, False), (bad, 1.0, None, False), (good, 5.0, None, True)]
        estimator = KKMeans(2, n_init=2, max_rerun=2, init_measure="inertia", device="cpu")
        estimator._predict_once = lambda K, init, A=None: results.pop(0)
        self.assertEqual(estimator.predict(np.eye(4)).tolist(), good.tolist())

    def test_choice_of_trial(self):
        """In a bipartite graph the two sides are the clusters: the lowest modularity, the highest likelihood"""
        A = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]])
        sides, other = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
        for init_measure, expected in (("modularity", other), ("likelihood", sides)):
            results = [(sides, 1.0, -0.5, True), (other, 1.0, 0.0, True)]
            estimator = KKMeans(2, n_init=2, init_measure=init_measure, device="cpu")
            estimator._predict_once = lambda K, init, A=None: results.pop(0)
            self.assertEqual(estimator.predict(np.eye(4), A=A).tolist(), expected.tolist())
        with self.assertRaises(ValueError):
            KKMeans(2, init_measure="likelihood", device="cpu").predict(np.eye(4))

    def test_distances(self):
        h, K = torch.rand(3, 20, dtype=torch.float64), torch.rand(20, 20, dtype=torch.float64)
        h_e = h[:, None] - torch.eye(20, dtype=torch.float64)[None]
        expected = torch.einsum("kni,ij,knj->kn", [h_e, K, h_e])
        np.testing.assert_allclose(backend._distances(h, K), expected)


if __name__ == "__main__":
    unittest.main()
