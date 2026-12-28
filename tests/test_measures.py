import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Datasets, StochasticBlockModel
from pygkernels.measure import CT_H, SCT_H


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


if __name__ == "__main__":
    unittest.main()
