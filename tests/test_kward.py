import unittest

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from pygkernels.cluster import KWard


def ward_by_definition(K, n_clusters):
    """Merge the pair of clusters with the smallest n_k n_l / (n_k + n_l) (h_k - h_l)^T K (h_k - h_l)"""
    clusters = [[i] for i in range(len(K))]
    while len(clusters) > n_clusters:
        costs = {}
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                h = np.zeros(len(K))
                h[clusters[a]], h[clusters[b]] = 1 / len(clusters[a]), -1 / len(clusters[b])
                size_a, size_b = len(clusters[a]), len(clusters[b])
                costs[a, b] = size_a * size_b / (size_a + size_b) * h @ K @ h
        a, b = min(costs, key=costs.get)
        clusters[a] += clusters.pop(b)
    labels = np.zeros(len(K), dtype=int)
    for label, nodes in enumerate(clusters):
        labels[nodes] = label
    return labels


class TestKWard(unittest.TestCase):
    def test_same_as_sklearn(self):
        X = np.random.RandomState(0).normal(size=(100, 3))
        for n_clusters in (2, 5, 20):
            expected = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X)
            result = KWard(n_clusters).predict(X @ X.T)
            self.assertAlmostEqual(adjusted_rand_score(expected, result), 1)

    def test_kernel_with_negative_eigenvalues(self):
        """Many measures are not positive semidefinite, some of their squared distances are negative"""
        for seed in range(5):
            K = np.random.RandomState(seed).normal(size=(15, 15))
            K = K + K.T
            self.assertAlmostEqual(adjusted_rand_score(ward_by_definition(K, 4), KWard(4).predict(K)), 1)

    def test_many_clusters(self):
        """Labels were kept in 8 bits"""
        X = np.random.RandomState(0).normal(size=(400, 3))
        self.assertEqual(len(set(KWard(300).predict(X @ X.T))), 300)

    def test_ties(self):
        """All distances are equal, so merges are random, but the number of clusters is not"""
        K = np.eye(20, dtype=int)
        results = [KWard(3, random_state=seed).predict(K).tolist() for seed in (0, 0, 1)]
        self.assertEqual([len(set(x)) for x in results], [3, 3, 3])
        self.assertEqual(results[0], results[1])
        self.assertNotEqual(results[0], results[2])


if __name__ == "__main__":
    unittest.main()
