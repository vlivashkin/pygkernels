import unittest

import networkx as nx
import numpy as np

from pygkernels.data import StochasticBlockModel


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


if __name__ == "__main__":
    unittest.main()
