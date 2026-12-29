import pickle
import unittest

import networkx as nx
import numpy as np

from pygkernels.data import Datasets, LFRGenerator, StochasticBlockModel
from pygkernels.score import modularity


class TestLFR(unittest.TestCase):
    model = LFRGenerator(100, 3, 2, 0.2, average_degree=6, max_degree=20, min_community=20, max_community=50)

    def test_seed(self):
        (A, _), (B, _) = self.model.generate_connected_graph(seed=1), self.model.generate_connected_graph(seed=1)
        self.assertTrue(np.array_equal(A, B))

    def test_generate_graph_like(self):
        (A, partition), info = Datasets()["news_2cl1_0.1"]
        generator = LFRGenerator.params_from_adj_matrix(A, partition)
        self.assertAlmostEqual(generator.tau1, 9.901, places=3)
        self.assertEqual(generator.generate_graph(seed=0)[0].shape, A.shape)

    def test_two_communities(self):
        (A, partition), info = Datasets()["karate"]
        generator = LFRGenerator.params_from_adj_matrix(A, partition)
        self.assertAlmostEqual(generator.tau2, 17.980, places=3)
        self.assertEqual(generator.generate_graph(seed=0)[0].shape, A.shape)


class TestConnectedGraph(unittest.TestCase):
    def test_sparse_sbm(self):
        model = StochasticBlockModel(30, 3, p_in=0.1, p_out=0.01)
        for seed in range(10):
            A, _ = model.generate_connected_graph(seed)
            self.assertTrue(nx.is_connected(nx.from_numpy_array(A)))


class TestDatasets(unittest.TestCase):
    def test_pickle(self):
        self.assertEqual(pickle.loads(pickle.dumps(Datasets())).karate[1]["n"], 34)

    def test_negative_modularity(self):
        for name, n, q in (("adjnoun", 112, -0.242), ("punta_banda", 214, -0.190), ("itc99_b04", 737, -0.079)):
            (A, gt), info = Datasets()[name]
            self.assertEqual(A.shape, (n, n))
            self.assertAlmostEqual(modularity(A, gt), q, places=3)

    def test_star_import(self):
        exec("from pygkernels.data import *", {})


if __name__ == "__main__":
    unittest.main()
