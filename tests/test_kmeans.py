import unittest

import numpy as np

from pygkernels.cluster import _kkmeans_pytorch as backend


class TestKMeans(unittest.TestCase):
    def test_inertia(self):
        """Sum of squared distances from the points to the centroid of their own cluster"""
        X = np.random.RandomState(0).normal(size=(40, 2)) + np.repeat([[0], [10]], 20, axis=0)
        h = np.zeros((2, 40))
        h[0, 0] = h[1, 20] = 1
        labels, inertia, _, _ = backend.predict(X @ X.T, h, 100, None, device="cpu")
        expected = sum(np.sum((X[labels == c] - X[labels == c].mean(axis=0)) ** 2) for c in (0, 1))
        self.assertAlmostEqual(float(inertia) / expected, 1, places=4)


if __name__ == "__main__":
    unittest.main()
