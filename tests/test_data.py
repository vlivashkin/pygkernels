import unittest

import networkx as nx
import numpy as np

from pygkernels.data import LFRGenerator, StochasticBlockModel


class TestLFR(unittest.TestCase):
    model = LFRGenerator(100, 3, 2, 0.2, average_degree=6, max_degree=20, min_community=20, max_community=50)

    def test_seed(self):
        (A, _), (B, _) = self.model.generate_connected_graph(seed=1), self.model.generate_connected_graph(seed=1)
        self.assertTrue(np.array_equal(A, B))


class TestConnectedGraph(unittest.TestCase):
    def test_sparse_sbm(self):
        model = StochasticBlockModel(30, 3, p_in=0.1, p_out=0.01)
        for seed in range(10):
            A, _ = model.generate_connected_graph(seed)
            self.assertTrue(nx.is_connected(nx.from_numpy_array(A)))


if __name__ == "__main__":
    unittest.main()
