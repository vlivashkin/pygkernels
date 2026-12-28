import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Samples, StochasticBlockModel
from pygkernels.measure import Abs_H, Comm_H, CT_H, DF_H, FE_D, Heat_H, distances, logComm_H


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
        for weights, dtype in (((1, 1e-10), np.float64), ((0.1, 0.2), np.float32), (np.ones(299), np.float32)):
            A = (np.diag(weights, 1) + np.diag(weights, -1)).astype(dtype)
            K = CT_H(A).get_K()
            np.testing.assert_allclose(K[0, 0] + K[-1, -1] - K[0, -1] - K[-1, 0], sum(1 / w for w in weights), rtol=1e-4)

    def test_dense_graph(self):
        """
        Complete bipartite graph, 40 + 60 nodes: the eigenvalues of A are q, -q, q = sqrt(40 * 60), and zeros.
        In log(exp(tA)) the parts differ from each other by exp(-tq) = 2e-11 only
        """
        sizes, t = np.repeat([40, 60], [40, 60]), 0.5
        same = sizes[:, None] == sizes
        g = np.exp(-t * np.sqrt(40 * 60))
        expected = np.where(same, 2 * g * (sizes * np.eye(100) - 1) + g**2, -(g**2))
        K = logComm_H((~same).astype(float)).get_K(t)
        np.testing.assert_allclose(K / g, expected / g, atol=1e-10)

    def test_log_kernels_do_not_jump(self):
        """The distances are the same with the leading term and without it"""
        A, _ = StochasticBlockModel(60, 2, p_in=0.3, p_out=0.1).generate_connected_graph(0)
        for kernel_class in (Comm_H, Heat_H, DF_H):
            kernel = kernel_class(A)
            t = next(t for t in np.arange(0.01, 10, 0.01) if kernel._get_small_R(t) is not None)
            for log in (kernel.get_logK, kernel.get_K) if kernel_class is Heat_H else (kernel.get_logK,):
                D = h.K_to_D(log(t))
                kernel.SMALL = 0
                np.testing.assert_allclose(D, h.K_to_D(log(t)), atol=1e-12)
                del kernel.SMALL

    def test_fe_keeps_numpy_settings(self):
        before = np.geterr()
        FE_D(Samples.diploma_matrix).get_D(1.0)
        self.assertEqual(np.geterr(), before)

    def test_names_are_different(self):
        self.assertEqual(len(set(x.name for x in distances)), len(distances))


if __name__ == "__main__":
    unittest.main()
