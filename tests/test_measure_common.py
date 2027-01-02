import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels import util
from pygkernels.data import Samples
from pygkernels.measure import distances, SP_D, FE_D, logFor_D, logKatz_D
from pygkernels.measure import For_H, Comm_H, Heat_H, DF_H
from pygkernels.measure import logPPR_D, logNHeat_D, logComm_D, logHeat_D, logDF_D


class TestShortcuts(unittest.TestCase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        util.configure_logging()

        self.A = np.array(
            [
                [1, 1, 0, 0, 1, 0],
                [1, 0, 1, 0, 1, 0],
                [0, 1, 0, 1, 0, 0],
                [0, 0, 1, 0, 1, 1],
                [1, 1, 0, 1, 0, 0],
                [0, 0, 0, 1, 0, 0],
            ]
        )
        self.D = np.array(
            [
                [3, 0, 0, 0, 0, 0],
                [0, 3, 0, 0, 0, 0],
                [0, 0, 2, 0, 0, 0],
                [0, 0, 0, 3, 0, 0],
                [0, 0, 0, 0, 3, 0],
                [0, 0, 0, 0, 0, 1],
            ]
        )
        self.L = np.array(
            [
                [2, -1, 0, 0, -1, 0],
                [-1, 3, -1, 0, -1, 0],
                [0, -1, 2, -1, 0, 0],
                [0, 0, -1, 3, -1, -1],
                [-1, -1, 0, -1, 3, 0],
                [0, 0, 0, -1, 0, 1],
            ]
        )

    def test_get_D(self):
        D = h.get_D(self.A)
        self.assertTrue(np.array_equal(D, self.D))

    def test_get_L(self):
        L = h.get_L(self.A)
        self.assertTrue(np.array_equal(L, self.L))


class TestMeasureCommon(unittest.TestCase):
    def test_chain_all_distances_more_than_zero(self):
        start, end, n_params = 0.1, 0.6, 30
        for distance in distances:
            distance = distance(Samples.chain_graph)
            for idx, param in enumerate(distance.scaler.scale_list(np.linspace(start, end, n_params))):
                D = distance.get_D(param)
                for i in range(D.shape[0]):
                    for j in range(D.shape[1]):
                        self.assertTrue(
                            D[i][j] >= 0, "{} < 0 at {}({}) {}/{}".format(D[i][j], distance.name, param, idx, n_params)
                        )

    def test_chain_all_distances_symmetry_matrix(self):
        start, end, n_params = 0.1, 0.6, 30
        for distance in distances:
            distance = distance(Samples.chain_graph)
            for param in distance.scaler.scale_list(np.linspace(start, end, n_params)):
                D = distance.get_D(param)
                for i in range(D.shape[0]):
                    for j in range(i + 1, D.shape[1]):
                        self.assertTrue(
                            np.allclose(D[i][j], D[j][i]), "{:0.3f} != {:0.3f} at {}, {}".format(D[i][j], D[j][i], i, j)
                        )

    def test_chain_all_distances_main_diagonal_zero(self):
        start, end, n_params = 0.0001, 0.5, 30
        for distance in distances:
            distance = distance(Samples.chain_graph)
            for param in np.linspace(start, end, n_params):
                D = distance.get_D(param)
                for i in range(D.shape[0]):
                    self.assertTrue(D[i][i] == 0)

    def test_grid_follows_the_degree(self):
        """If all weights are 100 times bigger, the same point of the grid gives the same kernel"""
        A = Samples.weighted
        for kernel in (For_H, Comm_H, Heat_H, DF_H):
            for x in (0.1, 0.5, 0.9):
                K, K100 = [k.get_K(k.scaler.scale(x)) for k in (kernel(A), kernel(100 * A))]
                np.testing.assert_allclose(K, K100, rtol=1e-6)
        self.assertAlmostEqual(DF_H(A).scaler.scale(0.5), 1 / A.sum(axis=0).mean())

    def test_grid_of_a_logarithm(self):
        """logPPR at every point of the grid is FE at this point, the other logarithms follow the same grid"""
        A = Samples.diploma_matrix
        rho, degree = np.linalg.eigvalsh(A).max(), A.sum(axis=0).mean()
        for x in np.linspace(0, 1, 11)[1:-1]:
            beta, alpha = FE_D(A).scaler.scale(x), logPPR_D(A).scaler.scale(x)
            np.testing.assert_allclose(logPPR_D(A).get_D(alpha), beta * FE_D(A).get_D(beta), atol=1e-7)
            np.testing.assert_allclose(logKatz_D(A).scaler.scale(x) * rho, alpha, rtol=1e-6)
            np.testing.assert_allclose(logNHeat_D(A).scaler.scale(x), alpha / (1 - alpha), rtol=1e-6)
            for measure in (logFor_D, logComm_D, logHeat_D, logDF_D):
                np.testing.assert_allclose(measure(A).scaler.scale(x) * degree, alpha / (1 - alpha), rtol=1e-6)

    def test_full_graph_SP_logFor_Walk_equality(self):
        param = 0.00001
        DSP = h.normalize(SP_D(Samples.chain_graph).get_D(-1))
        DlogFor = h.normalize(logFor_D(Samples.chain_graph).get_D(param))
        DWalk = h.normalize(logKatz_D(Samples.chain_graph).get_D(param))
        self.assertTrue(np.allclose(DSP, DlogFor, atol=0.01))
        self.assertTrue(np.allclose(DWalk, DSP, atol=0.01))
        self.assertTrue(np.allclose(DlogFor, DWalk, atol=0.01))


if __name__ == "__main__":
    unittest.main()
