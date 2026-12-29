import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Samples, StochasticBlockModel
from pygkernels.cluster import KKMeans
from pygkernels.cluster.kward import KWard
from pygkernels.measure import Abs_H, Comm_H, CT_H, DF_H, FE_D, Heat_H, distances, kernels, logComm_H
from pygkernels.measure import Abs_D, For_H, logAbs_D, logFor_D
from pygkernels.measure import logPPR_D, logPPR_H, logModifPPR_D, logModifPPR_H
from pygkernels.measure import logNHeat_D, logNHeat_H, logHeatPR_D, logHeatPR_H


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

    def test_absorption(self):
        """
        A walk goes along an edge with rate a_ij and is absorbed in a node with rate t * rates[i]. K_ij is the mean time
        in j, so K_ij * t * rates[j] is the probability to be absorbed in j
        """
        A, t, rates = np.array([[0.0, 2.0], [2.0, 0.0]]), 0.5, np.array([2.0, 6.0])  # it leaves at 1 and 3
        P = Abs_H(A, rates=rates).get_K(t) * t * rates
        np.testing.assert_allclose(P, [[5 / 11, 6 / 11], [2 / 11, 9 / 11]], atol=1e-12)

        A, _ = StochasticBlockModel(60, 3, p_in=0.4, p_out=0.1).generate_connected_graph(0)
        rates = np.random.default_rng(0).uniform(0.1, 5, len(A))
        for t in (0.01, 1, 100):
            P = Abs_H(A, rates=rates).get_K(t) * t * rates
            self.assertTrue(np.all(P > 0))
            np.testing.assert_allclose(P.sum(axis=1), 1, atol=1e-10)

    def test_absorption_rates_reach_all_versions(self):
        A, rates = Samples.diploma_matrix, np.arange(1, len(Samples.diploma_matrix) + 1)
        K = Abs_H(A, rates=rates).get_K(0.5)
        np.testing.assert_allclose(Abs_D(A, rates=rates).get_D(0.5), h.K_to_D(K), atol=1e-12)
        np.testing.assert_allclose(logAbs_D(A, rates=rates).get_D(0.5), h.K_to_D(np.log(K)), atol=1e-12)
        for wrong in (rates[:-1], -rates):
            self.assertRaises(AssertionError, Abs_H, A, rates=wrong)

    def test_fe_keeps_numpy_settings(self):
        before = np.geterr()
        FE_D(Samples.diploma_matrix).get_D(1.0)
        self.assertEqual(np.geterr(), before)

    def test_names_are_different(self):
        self.assertEqual(len(set(x.name for x in distances)), len(distances))


class TestSameMeasures(unittest.TestCase):
    """Measures with different names and equal distances. Only one of them is in the lists of measures"""

    def setUp(self):
        self.A, _ = StochasticBlockModel(60, 3, p_in=0.4, p_out=0.1).generate_connected_graph(0)
        rng = np.random.default_rng(0)
        weights = rng.uniform(0.5, 3, self.A.shape)
        self.A_weighted = self.A * (weights + weights.T)

    def test_logPPR(self):
        for A in (self.A, self.A_weighted):
            for alpha in (0.1, 0.5, 0.9):
                D = logPPR_D(A).get_D(alpha)
                np.testing.assert_allclose(logModifPPR_D(A).get_D(alpha), D, atol=1e-10)
                np.testing.assert_allclose(h.K_to_D(logModifPPR_H(A).get_K(alpha)), D, atol=1e-10)

    def test_absorption(self):
        """Equal rates give the forest kernel, rates equal to the degrees give modified PageRank"""
        for A in (self.A, self.A_weighted):
            for t in (0.1, 1, 10):
                np.testing.assert_allclose(t * Abs_H(A).get_K(t), For_H(A).get_K(1 / t), atol=1e-10)
                np.testing.assert_allclose(logAbs_D(A).get_D(t), logFor_D(A).get_D(1 / t), atol=1e-10)
                D = logPPR_D(A).get_D(1 / (1 + t))
                np.testing.assert_allclose(logAbs_D(A, rates=A.sum(axis=0)).get_D(t), D, atol=1e-10)

    def test_logNHeat(self):
        for A in (self.A, self.A_weighted):
            for t in (0.1, 1, 10):
                D = logNHeat_D(A).get_D(t)
                np.testing.assert_allclose(logHeatPR_D(A).get_D(t), D, atol=1e-10)
                np.testing.assert_allclose(h.K_to_D(logHeatPR_H(A).get_K(t)), D, atol=1e-10)

    def test_FE_is_logPPR_without_weights_only(self):
        beta = 0.5
        for A, same in ((self.A, True), (self.A_weighted, False)):
            D = beta * FE_D(A).get_D(beta)
            self.assertEqual(np.allclose(D, logPPR_D(A).get_D(np.exp(-beta)), atol=1e-10), same)

    def test_same_clusters(self):
        for one, another in ((logPPR_H, logModifPPR_H), (logNHeat_H, logHeatPR_H)):
            K1, K2 = (kernel_class(self.A).get_K(0.8) for kernel_class in (one, another))
            for estimator in (lambda: KWard(3, device="cpu"), lambda: KKMeans(3, device="cpu", random_state=0)):
                y1, y2 = (estimator().fit_predict(K, A=self.A) for K in (K1, K2))
                np.testing.assert_array_equal(y1, y2)

    def test_lists(self):
        for measures in (distances, kernels):
            self.assertFalse({"logModifPPR", "logHeatPR", "Abs", "logAbs"} & set(x.name for x in measures))


if __name__ == "__main__":
    unittest.main()
