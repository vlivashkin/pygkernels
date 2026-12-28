import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import StochasticBlockModel
from pygkernels.measure import CT_H


class TestMeasures(unittest.TestCase):
    def test_laplacian_pseudoinverse(self):
        for n in range(20, 150):
            A, _ = StochasticBlockModel(n, 2, p_in=0.3, p_out=0.1).generate_connected_graph(n)
            np.testing.assert_allclose(h.get_L(A) @ CT_H(A).get_K(), np.eye(n) - 1 / n, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
