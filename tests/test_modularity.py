import unittest

import networkx as nx
import numpy as np
import torch

from pygkernels.cluster import _kkmeans_pytorch
from pygkernels.data import Datasets
from pygkernels.score import modularity, modularity2


class TestModularityWithSelfLoops(unittest.TestCase):
    def _compare_with_networkx(self, A, partition):
        A, partition = np.asarray(A, dtype=np.float64), np.asarray(partition)
        communities = [set(np.flatnonzero(partition == c).tolist()) for c in np.unique(partition)]
        expected = nx.community.modularity(nx.from_numpy_array(A), communities)
        in_torch = _kkmeans_pytorch._modularity(torch.from_numpy(A).float(), torch.from_numpy(partition).long())
        self.assertAlmostEqual(modularity(A, partition), expected)
        self.assertAlmostEqual(modularity2(A, partition), expected)
        self.assertAlmostEqual(in_torch.item(), expected, places=5)

    def test_small_graph(self):
        A = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]])
        self._compare_with_networkx(A, [0, 0, 1, 1])
        self._compare_with_networkx(A, [0, 1, 1, 0])

    def test_eu_core(self):
        (A, partition), _ = Datasets()["eu-core"]
        self.assertGreater(np.trace(A), 0)
        self._compare_with_networkx(A, partition)


if __name__ == "__main__":
    unittest.main()
