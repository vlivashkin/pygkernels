import unittest

import numpy as np

from pygkernels.score import sns1


class TestScores(unittest.TestCase):
    def test_sns1_array(self):
        y_true, y_pred = [0, 0, 1, 1, 2], np.array([0, 0, 1, 2, 2])
        self.assertEqual(sns1(np.array(y_true), y_pred), sns1(y_true, y_pred))
        self.assertEqual(sns1([[0, 1], [2, 3], [4]], y_pred), sns1(y_true, y_pred))


if __name__ == "__main__":
    unittest.main()
