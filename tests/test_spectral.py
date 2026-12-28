import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from pygkernels.cluster import KMeans_sklearn, SpectralClustering_rubanov, SpectralClustering_sklearn
from pygkernels.data import StochasticBlockModel
from pygkernels.measure import PPR_H, logFor_H


class TestSpectralClustering(unittest.TestCase):
    def setUp(self):
        self.A, self.partition = StochasticBlockModel(100, 2, p_in=0.4, p_out=0.05).generate_graph(seed=0)

    def test_symmetric_kernel(self):
        """np.linalg.eig can return complex eigenvectors for it"""
        K = logFor_H(self.A).get_K(1)
        labels = SpectralClustering_rubanov(2, random_state=0).predict(K)
        self.assertGreater(adjusted_rand_score(self.partition, labels), 0.9)

    def test_real_eigenvectors(self):
        estimator = SpectralClustering_rubanov(5)
        for seed in range(20):  # many equal eigenvalues
            K = np.kron(np.eye(20), np.ones((5, 5))) + 1e-16 * np.random.RandomState(seed).normal(size=(100, 100))
            self.assertTrue(np.isrealobj(estimator._max_ort(K)))
            self.assertEqual(len(estimator.predict(K)), 100)

    def test_not_symmetric_kernel(self):
        labels = SpectralClustering_rubanov(2, random_state=0).predict(PPR_H(self.A).get_K(0.9))
        self.assertGreater(adjusted_rand_score(self.partition, labels), 0.9)

    def test_arguments(self):
        """All estimators are created in the same way, e.g. in scenario.ParallelByGraphs"""
        for estimator_class in (SpectralClustering_rubanov, SpectralClustering_sklearn, KMeans_sklearn):
            estimator = estimator_class(5, device="cpu", random_state=0)
            K = np.random.RandomState(0).random_sample((50, 50))
            K = K + K.T
            np.random.seed(0)
            labels = estimator.fit_predict(K).tolist()
            np.random.seed(1)
            self.assertEqual(estimator.fit_predict(K).tolist(), labels)


if __name__ == "__main__":
    unittest.main()
