import unittest
from itertools import combinations

import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_array, csr_array, csr_matrix
from scipy.sparse.csgraph import shortest_path

import pygkernels.measure.shortcuts as h
from pygkernels.data import Samples, StochasticBlockModel
from pygkernels.cluster import KKMeans
from pygkernels.cluster.kward import KWard
from pygkernels.measure import Abs_H, Comm_H, CT_H, DF_H, FE_D, Heat_H, distances, kernels
from pygkernels.measure import Abs_D, For_D, For_H, logAbs_D, logComm_H, logFor_D, logKatz_H
from pygkernels.measure import logHeat_H, NHeat_H, SP_D, CT_D
from pygkernels.measure import combine_kernels, FE_K, RSP_D, HeatPR_H, ModifPPR_H, logNHeat_D, logNHeat_H, logPPR_D, logPPR_H


class TestMeasures(unittest.TestCase):
    def test_laplacian_pseudoinverse(self):
        for n in range(20, 150):
            A, _ = StochasticBlockModel(n, 2, p_in=0.3, p_out=0.1).generate_connected_graph(n)
            np.testing.assert_allclose(h.get_L(A) @ CT_H(A).get_K(), np.eye(n) - 1 / n, atol=1e-8)

    def test_integer_matrix(self):
        A = np.ones((4, 4), dtype=int) - np.eye(4, dtype=int)
        np.testing.assert_allclose(CT_H(A).get_K(), np.eye(4) / 4 - 1 / 16, atol=1e-12)

    def test_kinds_of_matrices(self):
        A = (Samples.diploma_matrix != 0).astype(float)
        kinds = [csr_matrix(A), csr_array(A), coo_array(A), np.matrix(A), A.astype(bool), A.astype(np.uint8), A.astype(int)]
        for measure_class in kernels + distances + [SP_D, CT_D, CT_H, Abs_H]:
            measure = measure_class(A)
            param = measure.scaler.scale(0.4)
            expected = measure.get_D(param) if measure_class in distances + [SP_D, CT_D] else measure.get_K(param)
            for kind in kinds:
                other = measure_class(kind)
                result = other.get_D(param) if measure_class in distances + [SP_D, CT_D] else other.get_K(param)
                self.assertIs(type(result), np.ndarray)
                np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)

    def test_sparse_costs(self):
        A = Samples.diploma_matrix
        C = np.where(A != 0, 2.0, 0.0)
        np.testing.assert_allclose(RSP_D(A, C=csr_array(C)).get_D(0.5), RSP_D(A, C=C).get_D(0.5))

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
        A walk goes along an edge with rate a_ij and is absorbed in every node with rate t. K_ij is the mean time in j,
        so K_ij * t is the probability to be absorbed in j
        """
        A, t = np.array([[0.0, 2.0], [2.0, 0.0]]), 1.0
        np.testing.assert_allclose(Abs_H(A).get_K(t) * t, [[3 / 5, 2 / 5], [2 / 5, 3 / 5]], atol=1e-12)

    def test_logKatz_of_far_nodes(self):
        """For small t the logarithm of Katz is distance * log(t). The entries of far nodes must not be lost"""
        t = 1e-3
        K = logKatz_H(Samples.big_chain).get_K(t)
        np.testing.assert_allclose(K[0], np.arange(100) * np.log(t), atol=1e-3)

    def test_logarithm_keeps_the_kernel(self):
        kernel = CT_H(Samples.diploma_matrix)
        before = kernel.get_K().copy()
        kernel.get_logK(None)
        np.testing.assert_array_equal(kernel.get_K(), before)

    def test_exponentials_of_far_nodes(self):
        t, k = 1e-2, np.arange(60)
        expected = k * np.log(t) - np.cumsum(np.log(np.maximum(k, 1)))
        d = np.sum(Samples.big_chain, axis=0)
        walk = -np.cumsum(np.log(np.r_[1, d[:59]]))
        for kernel_class, logK in (
            (logComm_H, expected),
            (logHeat_H, expected),
            (HeatPR_H, expected + walk),
            (logNHeat_H, expected + walk + np.log(d[0] / d[k]) / 2),
        ):
            K = kernel_class(Samples.big_chain).get_K(t)[0, :60]
            np.testing.assert_allclose(np.log(K) if kernel_class is HeatPR_H else K, logK, atol=0.03)

    def test_exponentials_are_the_same_near(self):
        A, _ = StochasticBlockModel(60, 2, p_in=0.3, p_out=0.1).generate_connected_graph(0)
        L, d = h.get_L(A), np.sum(A, axis=0)
        for t in (0.01, 1, 30):
            for K, expected in (
                (h.expm_shifted(t * A), expm(t * A)),
                (NHeat_H(A).get_K(t), expm(-t * h.get_normalized_L(A))),
                (HeatPR_H(A).get_K(t), expm(-t * (np.eye(60) - h.get_P(A)))),
                (h.expm_shifted(t * (d.max() * np.eye(60) - L), t * d.max()), expm(-t * L)),
                (h.expm_shifted(-t * A), expm(-t * A)),
            ):
                np.testing.assert_allclose(K / np.abs(expected).max(), expected / np.abs(expected).max(), atol=1e-11)

    def test_fe_keeps_numpy_settings(self):
        before = np.geterr()
        FE_D(Samples.diploma_matrix).get_D(1.0)
        self.assertEqual(np.geterr(), before)

    def test_names_are_different(self):
        self.assertEqual(len(set(x.name for x in distances)), len(distances))


class TestSameMeasures(unittest.TestCase):
    """Measures with different names and equal distances"""

    def setUp(self):
        self.A, _ = StochasticBlockModel(60, 3, p_in=0.4, p_out=0.1).generate_connected_graph(0)
        rng = np.random.default_rng(0)
        weights = rng.uniform(0.5, 3, self.A.shape)
        self.A_weighted = self.A * (weights + weights.T)

    def test_logPPR(self):
        for A in (self.A, self.A_weighted):
            for alpha in (0.1, 0.5, 0.9):
                D = logPPR_D(A).get_D(alpha)
                np.testing.assert_allclose(h.K_to_D(ModifPPR_H(A).get_logK(alpha)), D, atol=1e-10)

    def test_Abs(self):
        """Abs is For with 1/t, and both have the same distances up to a factor at every point of the grid"""
        for A in (self.A, self.A_weighted):
            for x in np.linspace(0, 1, 11):
                t, t_For = Abs_H(A).scaler.scale(x), For_H(A).scaler.scale(x)
                np.testing.assert_allclose(Abs_H(A).get_K(t) * t, For_H(A).get_K(t_For), atol=1e-7)
                np.testing.assert_allclose(Abs_D(A).get_D(t) * t, For_D(A).get_D(t_For), atol=1e-7)
            for x in np.linspace(0, 1, 11)[1:]:
                t, t_For = logAbs_D(A).scaler.scale(x), logFor_D(A).scaler.scale(x)
                np.testing.assert_allclose(logAbs_D(A).get_D(t), logFor_D(A).get_D(t_For), atol=1e-7)

    def test_logNHeat(self):
        for A in (self.A, self.A_weighted):
            for t in (0.1, 1, 10):
                D = logNHeat_D(A).get_D(t)
                np.testing.assert_allclose(h.K_to_D(HeatPR_H(A).get_logK(t)), D, atol=1e-10)

    def test_FE_is_logPPR_without_weights_only(self):
        beta = 0.5
        for A, same in ((self.A, True), (self.A_weighted, False)):
            D = beta * FE_D(A).get_D(beta)
            self.assertEqual(np.allclose(D, logPPR_D(A).get_D(np.exp(-beta)), atol=1e-10), same)

    def test_kernel_and_distance(self):
        """The kernel and the distance of a measure are the same measure at every point of the grid"""
        for distance, kernel in zip(distances, kernels):
            distance, kernel = distance(self.A_weighted), kernel(self.A_weighted)
            for x in (0.1, 0.5, 0.9):
                D1 = distance.get_D(distance.scaler.scale(x)) ** (1 / (distance.power or 1))
                D2 = h.K_to_D(kernel.get_K(kernel.scaler.scale(x)))
                D1, D2 = D1 / np.linalg.norm(D1), D2 / np.linalg.norm(D2)
                np.testing.assert_allclose(D1, D2, atol=1e-10, err_msg=f"{distance.name} and {kernel.name}")

    def test_same_clusters(self):
        for one, another in ((logPPR_H, ModifPPR_H), (logNHeat_H, HeatPR_H)):
            K1, K2 = one(self.A).get_K(0.8), another(self.A).get_logK(0.8)
            for estimator in (lambda: KWard(3, device="cpu"), lambda: KKMeans(3, device="cpu", random_state=0)):
                y1, y2 = (estimator().fit_predict(K, A=self.A) for K in (K1, K2))
                np.testing.assert_array_equal(y1, y2)

    def test_combine_kernels(self):
        K1, K2 = logFor_D(self.A)._parent_kernel.get_K(1), For_H(self.A_weighted).get_K(1)
        D1, D2 = h.K_to_D(K1), h.K_to_D(K2)
        for weights in ((1, 0), (1, 0.2), (0, 3)):  # weights of distances with the same mean
            expected = weights[0] * D1 / D1.mean() + weights[1] * D2 / D2.mean()
            K = combine_kernels([K1, 100 * K2 + 5], weights)
            np.testing.assert_allclose(h.K_to_D(K) * len(K1), expected, atol=1e-10)
        np.testing.assert_allclose(combine_kernels([K1, K2]), combine_kernels([K1, K2], (1, 1)))

    def test_separate_costs(self):
        """RSP and FE take the probabilities of steps from A and their costs from C"""
        A, beta = self.A_weighted, 0.5
        C = np.divide(1, A, out=np.zeros_like(A), where=A > 0)
        for measure in (RSP_D, FE_D):
            np.testing.assert_allclose(measure(A, C).get_D(beta), measure(A).get_D(beta), atol=1e-10)
            np.testing.assert_allclose(measure(A, 3 * C).get_D(beta), 3 * measure(A).get_D(3 * beta), atol=1e-8)

        C = np.random.default_rng(0).uniform(1, 2, A.shape) * (A > 0)
        C = C + C.T
        shortest = shortest_path(C)
        for measure in (RSP_D, FE_D):  # β -> ∞: the shortest paths by costs, whatever the weights are
            np.testing.assert_allclose(measure(A, C).get_D(80), shortest, atol=0.2)
            self.assertFalse(np.allclose(measure(A).get_D(80), shortest, atol=0.2))
        np.testing.assert_allclose(FE_K(A, C=C).get_K(beta), h.D_to_K(FE_D(A, C).get_D(beta)))
        with self.assertRaises(ValueError):
            FE_D(A, 0 * A)

    def test_lists(self):
        """Every measure is in the lists once: no two of them have equal distances at the same points of the grid"""
        for measures in (distances, kernels):
            D = {}
            for measure in measures:
                m = measure(self.A_weighted)
                D[m.name] = []
                for t in m.scaler.scale_list((0.25, 0.5, 0.75)):
                    D_t = m.get_D(t) if measures is distances else h.K_to_D(m.get_K(t))
                    D[m.name].append(D_t / np.linalg.norm(D_t))
            self.assertEqual(len(D), len(measures))
            for name1, name2 in combinations(D, 2):
                self.assertGreater(np.linalg.norm(np.subtract(D[name1], D[name2])), 1e-3, f"{name1} and {name2}")


if __name__ == "__main__":
    unittest.main()
