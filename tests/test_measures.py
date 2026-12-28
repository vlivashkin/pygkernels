import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Samples, StochasticBlockModel
from pygkernels.measure import CT_H, FE_D, distances


class TestMeasures(unittest.TestCase):
    def test_laplacian_pseudoinverse(self):
        for n in range(20, 150):
            A, _ = StochasticBlockModel(n, 2, p_in=0.3, p_out=0.1).generate_connected_graph(n)
            np.testing.assert_allclose(h.get_L(A) @ CT_H(A).get_K(), np.eye(n) - 1 / n, atol=1e-8)

    def test_fe_keeps_numpy_settings(self):
        before = np.geterr()
        FE_D(Samples.diploma_matrix).get_D(1.0)
        self.assertEqual(np.geterr(), before)

    def test_names_are_different(self):
        self.assertEqual(len(set(x.name for x in distances)), len(distances))


if __name__ == "__main__":
    unittest.main()
