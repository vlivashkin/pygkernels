import unittest

import numpy as np

from pygkernels.util import linspace


class TestLinspace(unittest.TestCase):
    def test_from_zero(self):
        self.assertTrue(np.allclose(linspace(0, 1, 3), [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]))

    def test_from_any_start(self):
        self.assertTrue(np.allclose(linspace(2, 3, 3), [2, 2.05, 2.25, 2.5, 2.75, 2.95, 3]))


if __name__ == "__main__":
    unittest.main()
