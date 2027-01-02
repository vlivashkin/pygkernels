import unittest
import warnings
from functools import partial
from unittest import mock

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

import pygkernels.measure.shortcuts as h
from pygkernels.data import Samples, StochasticBlockModel
from pygkernels.measure import (
    kernels,
    Abs_H,
    Comm_H,
    CT_H,
    For_H,
    Heat_H,
    HeatPR_H,
    Katz_H,
    logPPR_H,
    ModifPPR_H,
    PPR_H,
    SCT_H,
)
from pygkernels.measure.walk import rows


class TestRows(unittest.TestCase):
    def setUp(self):
        A, _ = StochasticBlockModel(60, 3, p_in=0.4, p_out=0.1).generate_connected_graph(0)
        weights = np.random.default_rng(0).uniform(0.3, 3, A.shape)
        self.graphs = {
            "sbm": A.astype(float),
            "weights": A * (weights + weights.T),
            "hubs": nx.to_numpy_array(nx.barabasi_albert_graph(200, 3, seed=0)),
            "two parts": np.kron(np.eye(2), A),
        }

    def same(self, rows, K, rtol=1e-8):
        empty = np.isneginf(K)
        np.testing.assert_array_equal(np.isneginf(rows), empty)
        np.testing.assert_allclose(rows[~empty], K[~empty], rtol=rtol, atol=rtol if empty.any() or K.min() < 0 else 0)

    def test_rows_of_the_full_matrix(self):
        nodes = [3, 0, 59]
        for graph, A in self.graphs.items():
            for kernel_class in kernels + [Abs_H]:
                if graph == "two parts" and kernel_class.name in ("RSP", "FE", "SP-CT"):
                    continue
                dense, sparse = kernel_class(A), kernel_class(csr_matrix(A))
                for x in (0.05, 0.3, 0.6):
                    param = dense.scaler.scale(x)
                    self.assertAlmostEqual(sparse.scaler.scale(x) / param, 1)
                    with self.subTest(graph=graph, kernel=kernel_class.__name__, x=x):
                        self.same(sparse.get_rows(param, nodes), dense.get_K(param)[nodes])

    def test_threads_give_the_same_numbers(self):
        for graph, A in self.graphs.items():
            for kernel_class in (Katz_H, Heat_H, logPPR_H, ModifPPR_H):
                kernel = kernel_class(csr_matrix(A))
                param = kernel.scaler.scale(0.6)
                expected = kernel.get_rows(param, slice(None))
                for n_jobs, edges in ((2, 100), (3, 7), (-1, 1), (2, 100000)):
                    with self.subTest(graph=graph, kernel=kernel_class.__name__, n_jobs=n_jobs, edges=edges):
                        with mock.patch("pygkernels.measure.walk.EDGES_IN_PART", edges):
                            rows = kernel.get_rows(param, slice(None), n_jobs=n_jobs)
                        np.testing.assert_array_equal(rows, expected)

    def test_nearest(self):
        for graph, A in self.graphs.items():
            for kernel_class in (Katz_H, logPPR_H, ModifPPR_H, CT_H, SCT_H):
                kernel = kernel_class(csr_matrix(A))
                param = kernel.scaler.scale(0.3)
                self.assertEqual([x.shape for x in kernel.nearest(param, [], 5)], [(0, 5), (0, 5)])
                for k in (0, 1, 7, 1000):
                    with self.subTest(graph=graph, kernel=kernel_class.__name__, k=k):
                        with mock.patch("pygkernels.measure.walk.rows", partial(rows, block=3 * len(A))):
                            K = kernel.get_rows(param, slice(None))
                            nodes, values = kernel.nearest(param, slice(None), k)
                        self.assertEqual(nodes.shape, (len(A), min(k, len(A) - 1)))
                        for i, row in enumerate(K):
                            others = [j for j in np.argsort(-row, kind="stable") if j != i]
                            self.assertEqual(nodes[i].tolist(), others[:k])
                            np.testing.assert_array_equal(values[i], row[others[:k]])

    def test_blocks_give_the_same_rows(self):
        kernel = logPPR_H(self.graphs["weights"])
        K = kernel.get_rows(0.5, slice(None))
        with mock.patch("pygkernels.measure.walk.rows", partial(rows, block=7 * 60)):
            np.testing.assert_allclose(kernel.get_rows(0.5, slice(None)), K, rtol=1e-7)

    def test_long_walks_have_the_same_distances(self):
        for A in (self.graphs["sbm"], self.graphs["weights"]):
            kernel = Heat_H(A)
            param = kernel.scaler.scale(0.9)
            D = h.K_to_D(kernel.get_K(param))
            np.testing.assert_allclose(h.K_to_D(kernel.get_rows(param, slice(None), rtol=1e-14)), D, atol=1e-12)

    def test_far_nodes(self):
        A = Samples.big_chain
        for kernel_class, param in ((logPPR_H, 0.01), (ModifPPR_H, 0.3)):
            kernel = kernel_class(A)
            self.same(kernel.get_rows(param, [0]), kernel.get_K(param)[[0]])
            self.assertLess(kernel.get_rows(param, [0])[0, 99], 1e-50)

    def test_precision_is_kept(self):
        kernel = PPR_H(nx.to_numpy_array(nx.grid_2d_graph(15, 15)))
        K = kernel.get_K(0.97)
        for rtol in (1e-3, 1e-6, 1e-10):
            np.testing.assert_allclose(kernel.get_rows(0.97, range(5), rtol=rtol), K[:5], rtol=rtol)

    def test_kinds_of_nodes(self):
        kernel = ModifPPR_H(self.graphs["sbm"])
        K = kernel.get_K(0.5)
        mask = np.arange(60) < 4
        for nodes in (7, [7, 2], np.array([7, 2]), range(3), slice(2, 5), mask):
            expected = K[np.atleast_1d(np.arange(60)[nodes])]
            np.testing.assert_allclose(kernel.get_rows(0.5, nodes), expected, rtol=1e-8)

    def test_refused(self):
        A = self.graphs["sbm"]
        directed, lonely = np.triu(A), np.pad(A, (0, 1))
        rho = Katz_H(A).scaler.rho
        for kernel_class, graph, param in (
            (PPR_H, directed, 0.5),
            (Comm_H, -A, 0.5),
            (ModifPPR_H, lonely, 0.5),
            (ModifPPR_H, A, -0.5),
            (PPR_H, A, 1),
            (Katz_H, A, 1 / rho),
            (Katz_H, A, (1 - 1e-15) / rho),
        ):
            with self.assertRaises(ValueError):
                kernel_class(graph).get_rows(param, [0])

    def test_too_many_steps(self):
        with mock.patch("pygkernels.measure.walk.MAX_STEPS", 1000):
            for kernel_class, param in ((ModifPPR_H, 1 - 1e-12), (For_H, 1e12)):
                with self.assertRaises(ValueError):
                    kernel_class(Samples.big_chain).get_rows(param, [0])

    def test_walk_without_order(self):
        kernel = HeatPR_H(self.graphs["sbm"])
        with self.assertWarns(UserWarning):
            kernel.get_rows(200, [0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kernel.get_rows(2, [0])


if __name__ == "__main__":
    unittest.main()
