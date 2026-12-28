import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Datasets, StochasticBlockModel
from pygkernels.measure import Abs_H, CT_H, Katz_H, SCT_H, logAbs_H, logKatz_H


class TestCommuteTime(unittest.TestCase):
    def test_pseudoinverse(self):
        graphs = [StochasticBlockModel(n, 2, p_in=0.3, p_out=0.1).generate_connected_graph(n)[0] for n in range(20, 150)]
        for A in graphs + [Datasets().karate[0][0]]:
            K = CT_H(A).get_K()
            n = len(A)
            np.testing.assert_allclose(K.sum(axis=0), 0, atol=1e-8)
            np.testing.assert_allclose(h.get_L(A) @ K, np.eye(n) - 1 / n, atol=1e-8)

    def test_not_connected(self):
        A = np.kron(np.eye(2), np.ones((3, 3)) - np.eye(3))
        np.testing.assert_allclose(CT_H(A).get_K(), np.kron(np.eye(2), (np.eye(3) - 1 / 3) / 3), atol=1e-12)

    def test_sigmoid_commute_time(self):
        """If the zero eigenvalue is inverted, all values of the kernel are the same"""
        K = SCT_H(Datasets().karate[0][0]).get_K(1)
        self.assertGreater(K.std(), 0.1)


class TestSmallValues(unittest.TestCase):
    """The logarithm needs all elements to be positive, and for distant nodes they are tiny"""

    def setUp(self):
        self.path = np.diag(np.ones(31), 1) + np.diag(np.ones(31), -1)

    def test_katz(self):
        for param in (0.1, 0.5, 0.9):
            kernel = Katz_H(self.path)
            K = kernel.get_K(kernel.scaler.scale(param))
            self.assertGreater(K.min(), 0)
            self.assertTrue(np.all(np.isfinite(logKatz_H(self.path).get_K(kernel.scaler.scale(param)))))

    def test_abs(self):
        for t in (0.5, 0.9, 1 - 1e-9):
            K = Abs_H(self.path).get_K(t)
            np.testing.assert_allclose((np.diag(self.path.sum(axis=0)) - (1 - t) * self.path) @ K, np.eye(32), atol=1e-12)
            self.assertGreater(K.min(), 0)
            self.assertTrue(np.all(np.isfinite(logAbs_H(self.path).get_K(t))))

    def test_abs_limit(self):
        """There is no inverse at t = 0, the kernel becomes the pseudo-inverse of the Laplacian"""
        np.testing.assert_allclose(Abs_H(self.path).get_K(0), CT_H(self.path).get_K())


if __name__ == "__main__":
    unittest.main()
