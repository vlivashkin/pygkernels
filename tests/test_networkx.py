import unittest

import networkx as nx
import numpy as np

from pygkernels.measure import distances, kernels, logPPR_H, ModifPPR_H, RSP_K


class TestNetworkx(unittest.TestCase):
    def setUp(self):
        G = nx.karate_club_graph()
        self.A = nx.to_numpy_array(G)
        self.G = nx.relabel_nodes(G, {i: f"member {i}" for i in G})

    def test_same_as_the_matrix(self):
        for measure_class in kernels + distances:
            with self.subTest(measure=measure_class.__name__):
                by_graph, by_matrix = measure_class(self.G), measure_class(self.A)
                method = "get_K" if measure_class in kernels else "get_D"
                param = by_matrix.scaler.scale(0.3)
                self.assertAlmostEqual(by_graph.scaler.scale(0.3), param)
                expected = getattr(by_matrix, method)(param)
                np.testing.assert_allclose(getattr(by_graph, method)(param), expected, rtol=1e-9, atol=1e-9)
                self.assertEqual(list(by_graph.nodes), list(self.G))
                self.assertEqual(list(by_matrix.nodes), list(range(34)))

    def test_rows_by_names(self):
        for kernel_class in (logPPR_H, RSP_K):
            kernel = kernel_class(self.G)
            K = kernel.get_K(0.5)
            for nodes, expected in (
                (["member 7", "member 0"], [7, 0]),
                (np.array(["member 3"]), [3]),
                ("member 33", [33]),
                (slice(None), range(34)),
                ([], []),
            ):
                np.testing.assert_allclose(kernel.get_rows(0.5, nodes), K[list(expected)], rtol=1e-7)

    def test_nearest_by_names(self):
        kernel = ModifPPR_H(self.G)
        nodes, values = kernel.nearest(0.5, ["member 0", "member 33"], k=3)
        found, expected = ModifPPR_H(self.A).nearest(0.5, [0, 33], k=3)
        self.assertEqual(nodes, [[f"member {i}" for i in row] for row in found])
        np.testing.assert_allclose(values, expected)

    def test_numbers_are_names_too(self):
        G = nx.Graph([(30, 20), (20, 10), (10, 0)])
        kernel = ModifPPR_H(G)
        self.assertEqual(kernel.nodes, [30, 20, 10, 0])
        np.testing.assert_array_equal(kernel.get_rows(0.5, [0]), kernel.get_rows(0.5, slice(3, 4)))
        np.testing.assert_array_equal(kernel.get_rows(0.5, 10), kernel.get_rows(0.5, slice(2, 3)))

    def test_pairs_are_names_too(self):
        kernel = ModifPPR_H(nx.grid_2d_graph(3, 3))
        self.assertEqual(kernel.get_rows(0.5, (0, 1)).shape, (1, 9))
        self.assertEqual(kernel.get_rows(0.5, [(0, 1), (2, 2)]).shape, (2, 9))

    def test_no_such_node(self):
        kernel = ModifPPR_H(self.G)
        for nodes in ("member 34", ["member 1", "member 34"], 5, [5]):
            with self.assertRaisesRegex(KeyError, "no nodes"):
                kernel.get_rows(0.5, nodes)

    def test_directed_graph_is_refused(self):
        for measure_class in kernels + distances:
            with self.assertRaisesRegex(ValueError, "directed"):
                measure_class(nx.DiGraph([(0, 1), (1, 2)]))

    def test_parallel_edges_add_up(self):
        G = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
        A = np.array([[0, 2, 0], [2, 0, 1], [0, 1, 0]])
        np.testing.assert_allclose(ModifPPR_H(G).get_K(0.5), ModifPPR_H(A).get_K(0.5))
