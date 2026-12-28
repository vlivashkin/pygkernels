import itertools
import unittest

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from pygkernels import score


class TestScores(unittest.TestCase):
    def setUp(self):
        self.random_state = np.random.RandomState(0)

    def _partitions(self, n=12):
        for k_true, k_pred in itertools.product((1, 2, 4), (1, 2, 4)):
            yield self.random_state.randint(k_true, size=n), self.random_state.randint(k_pred, size=n)

    def test_max_accuracy(self):
        """The best part of right answers among all ways to give names of classes to clusters"""
        for y_true, y_pred in self._partitions():
            names = list(range(4))
            best = max(np.mean(y_true == np.array(perm)[y_pred]) for perm in itertools.permutations(names))
            self.assertAlmostEqual(score.max_accuracy(y_true, y_pred), best)
            self.assertAlmostEqual(score.max_accuracy(list("abcd"[x] for x in y_true), y_pred.tolist()), best)
            self.assertAlmostEqual(score.FC(y_true, y_pred), 1 - best)

    def test_many_classes(self):
        """There are 20! permutations of 20 classes"""
        y = np.arange(20).repeat(3)
        self.assertEqual(score.max_accuracy(y, 19 - y), 1)
        self.assertEqual(score.FC(y, 19 - y), 0)

    def test_rand_index(self):
        for y_true, y_pred in self._partitions():
            pairs = list(itertools.combinations(range(12), 2))
            expected = np.mean([(y_true[i] == y_true[j]) == (y_pred[i] == y_pred[j]) for i, j in pairs])
            self.assertAlmostEqual(score.rand_index(y_true, y_pred), expected)

    def test_triplet_measure(self):
        """The part of triplets (i, j, a) with d(i, j) < d(i, a), where only i and j are of the same class"""
        D = self.random_state.randint(5, size=(12, 12))
        D = D + D.T
        y = self.random_state.randint(3, size=12)
        good = [
            D[i, j] < D[i, a]
            for i, j, a in itertools.permutations(range(12), 3)
            if y[i] == y[j] and y[i] != y[a]
        ]
        self.assertAlmostEqual(score.triplet_measure(y, D), np.mean(good))

    def test_ranking(self):
        for with_ties in (False, True):
            x, y = self.random_state.permutation(20), self.random_state.permutation(20)
            if with_ties:
                x, y = x // 3, y // 5
            self.assertAlmostEqual(score.ranking(x, y), spearmanr(x, y)[0])

    def test_copeland(self):
        self.assertEqual(score.copeland([("a", 1), ("b", 3), ("c", 2)]), {"a": -2, "b": 2, "c": 0})

    def test_sns1(self):
        y_true, y_pred = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 0, 1, 1, 1, 1])
        N11, N10, N01, N00 = 4, 2, 3, 6
        expected = (N11 / (N11 + N10) + N11 / (N11 + N01) + N00 / (N00 + N10) + N00 / (N00 + N01)) / 4
        for a, b in itertools.product((y_true, y_true.tolist(), list("aaabbb")), (y_pred, y_pred.tolist())):
            self.assertAlmostEqual(score.sns1(a, b), expected)


if __name__ == "__main__":
    unittest.main()
