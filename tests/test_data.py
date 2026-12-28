import copy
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


class TestStochasticBlockModel(unittest.TestCase):
    def test_graph_by_definition(self):
        """Every pair of nodes is a separate call of np.random.choice, row by row"""
        for model in (
            StochasticBlockModel(20, 2, p_in=0.3, p_out=0.1),
            StochasticBlockModel(20, 3, balance=0.5, p_in=0.7, p_out=0.2),
            StochasticBlockModel(20, 2, cluster_sizes=[5, 15], probability_matrix=np.array([[0.9, 0.05], [0.05, 0.4]])),
        ):
            A, partition = model.generate_graph(seed=5)
            random_state = np.random.RandomState(5)
            expected = np.zeros((20, 20))
            for i in range(20):
                for j in range(i + 1, 20):
                    if model.probability_matrix_mode:
                        p = model.probability_matrix[partition[i], partition[j]]
                    else:
                        p = model.p_in if partition[i] == partition[j] else model.p_out
                    expected[i, j] = expected[j, i] = random_state.choice([0, 1], p=[1 - p, p])
            self.assertTrue(np.array_equal(A, expected))

    def test_cluster_sizes(self):
        cluster_sizes = [10, 9]
        model = StochasticBlockModel(20, 2, cluster_sizes=cluster_sizes, p_in=0.3, p_out=0.1)
        self.assertEqual(cluster_sizes, [10, 9])
        self.assertEqual(list(model.cluster_sizes), [11, 9])
        with self.assertRaises(ValueError):
            StochasticBlockModel(20, 2, cluster_sizes=[10, 25], p_in=0.3, p_out=0.1)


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


class TestDatasets(unittest.TestCase):
    def test_labels_match_info(self):
        """Class i has info["S"][i] nodes and edge probabilities info["P"][i]"""
        datasets = Datasets()
        for name in ("karate", "dolphins", "polbooks", "football", "cora_EC", "eurosis", "sp_school_day_1"):
            (A, partition), info = datasets[name]
            self.assertEqual(np.bincount(partition).tolist(), info["S"].tolist(), name)
            classes = np.eye(info["k"])[partition]
            n_edges = classes.T @ A @ classes
            n_pairs = np.outer(info["S"], info["S"]) - np.diag(info["S"])
            np.testing.assert_allclose(n_edges / n_pairs, info["P"], err_msg=name)

    def test_attributes(self):
        datasets = Datasets()
        self.assertEqual(datasets.karate[1]["n"], 34)
        self.assertFalse(hasattr(datasets, "no_such_dataset"))
        self.assertEqual(copy.copy(datasets).karate[1]["n"], 34)

    def test_star_import(self):
        namespace = {}
        exec("from pygkernels.data import *", namespace)
        self.assertIn("Datasets", namespace)


if __name__ == "__main__":
    unittest.main()
