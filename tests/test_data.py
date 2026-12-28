import unittest

import networkx as nx
import numpy as np

from pygkernels.data import StochasticBlockModel


class TestConnectedGraph(unittest.TestCase):
    def test_sparse_sbm(self):
        model = StochasticBlockModel(30, 3, p_in=0.1, p_out=0.01)
        for seed in range(10):
            A, _ = model.generate_connected_graph(seed)
            self.assertTrue(nx.is_connected(nx.from_numpy_array(A)))


if __name__ == "__main__":
    unittest.main()
