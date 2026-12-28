import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Samples, StochasticBlockModel
from pygkernels.measure import Abs_H, CT_H, FE_D, distances


class TestMeasures(unittest.TestCase):
    def test_laplacian_pseudoinverse(self):
        for n in range(20, 150):
            A, _ = StochasticBlockModel(n, 2, p_in=0.3, p_out=0.1).generate_connected_graph(n)
            for K in (CT_H(A).get_K(), Abs_H(A).get_K(0)):
                np.testing.assert_allclose(h.get_L(A) @ K, np.eye(n) - 1 / n, atol=1e-8)

    def test_integer_matrix(self):
        A = np.ones((4, 4), dtype=int) - np.eye(4, dtype=int)
        for K in (CT_H(A).get_K(), Abs_H(A).get_K(0)):
            np.testing.assert_allclose(K, np.eye(4) / 4 - 1 / 16, atol=1e-12)

    def test_commute_time_of_a_path(self):
        """The resistance of a path is the sum of 1 / weight, also if the weights are very different or float32"""
        for weights, dtype in (((1, 1e-10), np.float64), ((0.1, 0.2), np.float32)):
            A = np.zeros((3, 3), dtype=dtype)
            A[0, 1] = A[1, 0] = weights[0]
            A[1, 2] = A[2, 1] = weights[1]
            K = CT_H(A).get_K()
            np.testing.assert_allclose(K[0, 0] + K[2, 2] - K[0, 2] - K[2, 0], sum(1 / w for w in weights), rtol=1e-4)

    def test_fe_keeps_numpy_settings(self):
        before = np.geterr()
        FE_D(Samples.diploma_matrix).get_D(1.0)
        self.assertEqual(np.geterr(), before)

    def test_names_are_different(self):
        self.assertEqual(len(set(x.name for x in distances)), len(distances))


if __name__ == "__main__":
    unittest.main()
