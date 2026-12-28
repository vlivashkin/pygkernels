import unittest

import networkx as nx
import numpy as np
import torch

from pygkernels.cluster import _kkmeans_pytorch
from pygkernels.data import Datasets
from pygkernels.score import modularity


class TestModularity(unittest.TestCase):
    def test_self_loops(self):
        (A, partition), _ = Datasets()["eu-core"]  # has self-loops
        A = A.astype(np.float64)
        communities = [set(np.flatnonzero(partition == c).tolist()) for c in np.unique(partition)]
        expected = nx.community.modularity(nx.from_numpy_array(A), communities)
        in_torch = _kkmeans_pytorch._modularity(torch.from_numpy(A).float(), torch.from_numpy(partition).long())
        self.assertAlmostEqual(modularity(A, partition), expected)
        self.assertAlmostEqual(in_torch.item(), expected, places=5)


if __name__ == "__main__":
    unittest.main()
