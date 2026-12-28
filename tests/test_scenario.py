import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from pygkernels.cluster import KKMeans, KWard, SpectralClustering_rubanov
from pygkernels.data import StochasticBlockModel
from pygkernels.measure import SP_D, logComm_H, logKatz_H
from pygkernels.scenario import ParallelByGraphs, RejectCurve


class TestParallelByGraphs(unittest.TestCase):
    def setUp(self):
        self.graphs, _ = StochasticBlockModel(40, 2, p_in=0.5, p_out=0.1).generate_graphs(4)

    def _perform(self, params, estimator_class=KKMeans, kernel_class=logComm_H, n_graphs=4, **kwargs):
        gridsearch = ParallelByGraphs(adjusted_rand_score, params)
        return gridsearch.perform(estimator_class, kernel_class, self.graphs[:n_graphs], 2, **kwargs)

    def test_readme_example(self):
        for n_jobs in (1, 2, -1):
            params, ari, error = self._perform([0.2, 0.5], n_jobs=n_jobs)
            self.assertEqual(params.tolist(), [0.2, 0.5])
            self.assertGreater(ari.max(), 0.8)
            self.assertEqual(len(error), 2)

    def test_single_graph(self):
        self.assertGreater(self._perform([0.2, 0.5], n_graphs=1)[1].max(), 0.8)

    def test_all_estimators(self):
        for estimator_class in (KWard, SpectralClustering_rubanov):
            for n_jobs in (1, 2):
                self.assertGreater(self._perform([0.2, 0.5], estimator_class, n_jobs=n_jobs)[1].max(), 0.5)

    def test_params(self):
        for params in ([0.2, 0.5], (0.2, 0.5), np.array([0.2, 0.5])):
            self.assertEqual(ParallelByGraphs(None, params).params_flat.tolist(), [0.2, 0.5])
        self.assertEqual(ParallelByGraphs(None, 3).params_flat.tolist(), [0, 0.5, 1])

    def test_ignore_errors(self):
        """logKatz does not exist at the start of the range"""
        gridsearch = ParallelByGraphs(adjusted_rand_score, [0, 0.5], ignore_errors=True)
        self.assertEqual(gridsearch.perform(KKMeans, logKatz_H, self.graphs, 2)[0].tolist(), [0.5])


class TestRejectCurve(unittest.TestCase):
    def test_curve(self):
        """Pairs are taken from the closest one; x is the part of pairs from different classes, y from the same class"""
        D = np.array([[0, 1, 3, 5], [1, 0, 2, 6], [3, 2, 0, 4], [5, 6, 4, 0]])
        x, y = RejectCurve._reject_curve(D, [0, 0, 1, 1], need_shuffle=False)
        np.testing.assert_allclose(x, [0, 0, 0.25, 0.5, 0.5, 0.75, 1])
        np.testing.assert_allclose(y, [0, 0.5, 0.5, 0.5, 1, 1, 1])

    def test_perform(self):
        column = (30, 2, 0.8, 0.1)
        curves = RejectCurve([column], [SP_D], StochasticBlockModel, {column: {"SP": 0}}).perform(3)
        self.assertEqual(len(curves[column]["SP"]), 3)
        for x, y in curves[column]["SP"]:
            self.assertGreater(np.mean(y), np.mean(x))  # nodes of the same class are closer


if __name__ == "__main__":
    unittest.main()
