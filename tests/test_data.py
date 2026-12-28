import unittest

import networkx as nx
import numpy as np

from pygkernels.data import Datasets, LFRGenerator, StochasticBlockModel


class TestConnectedGraph(unittest.TestCase):
    def test_sparse_sbm(self):
        model = StochasticBlockModel(30, 3, p_in=0.1, p_out=0.01)
        added_edges = 0
        for seed in range(10):
            A, _ = model.generate_graph(seed)
            A_connected, _ = model.generate_connected_graph(seed)
            self.assertTrue(nx.is_connected(nx.from_numpy_array(A_connected)))
            self.assertTrue(np.array_equal(A_connected, A_connected.T))
            self.assertTrue(np.all(A_connected >= A))
            n_components = nx.number_connected_components(nx.from_numpy_array(A))
            self.assertEqual(np.sum(A_connected - A), 2 * (n_components - 1))
            added_edges += n_components - 1
        self.assertGreater(added_edges, 0)


class TestSeeds(unittest.TestCase):
    models = [
        StochasticBlockModel(50, 2, p_in=0.3, p_out=0.1),
        LFRGenerator(100, 3, 2, 0.2, average_degree=6, max_degree=20, min_community=20, max_community=50),
    ]

    @staticmethod
    def _equal(graph1, graph2):
        return np.array_equal(graph1[0], graph2[0]) and list(graph1[1]) == list(graph2[1])

    def test_same_seed_same_graph(self):
        for model in self.models:
            for method in (model.generate_graph, model.generate_connected_graph):
                self.assertTrue(self._equal(method(seed=10), method(seed=10)))
                self.assertFalse(self._equal(method(seed=10), method(seed=11)))

    def test_batches(self):
        for model in self.models:
            batch, same, other = [model.generate_graphs(3, seed=seed)[0] for seed in (0, 0, 3)]
            self.assertTrue(all(self._equal(x, y) for x, y in zip(batch, same)))
            self.assertFalse(any(self._equal(x, y) for x in batch for y in other))

    def test_global_state_is_not_touched(self):
        for model in self.models:
            np.random.seed(0)
            expected = np.random.random()
            np.random.seed(0)
            model.generate_connected_graph(seed=10)
            self.assertEqual(np.random.random(), expected)


class TestLFR(unittest.TestCase):
    model = LFRGenerator(100, 3, 2, 0.2, average_degree=6, max_degree=20, min_community=20, max_community=50)

    def test_generate_graph_like(self):
        (A, partition), info = Datasets()["news_2cl1_0.1"]
        generator = LFRGenerator.params_from_adj_matrix(A, partition)
        A_like, partition_like = generator.generate_graph(seed=0)
        self.assertEqual(A_like.shape, A.shape)
        self.assertEqual(len(set(partition_like)), info["k"])

    def test_exponent_is_not_limited(self):
        (A, partition), _ = Datasets()["news_2cl1_0.1"]
        self.assertAlmostEqual(LFRGenerator.params_from_adj_matrix(A, partition).tau1, 9.901, places=3)

    def test_no_self_loops(self):
        for seed in range(5):
            A, _ = self.model.generate_graph(seed)
            self.assertEqual(np.trace(A), 0)


if __name__ == "__main__":
    unittest.main()
