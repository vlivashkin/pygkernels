import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from pygkernels.cluster import KKMeans, SpectralClustering_rubanov
from pygkernels.data import StochasticBlockModel
from pygkernels.measure import logComm_H
from pygkernels.scenario import ParallelByGraphs


class TestParallelByGraphs(unittest.TestCase):
    def test_readme_example(self):
        graphs, _ = StochasticBlockModel(40, 2, p_in=0.5, p_out=0.1).generate_graphs(4)
        gridsearch = ParallelByGraphs(adjusted_rand_score, np.array([0.2, 0.5]))
        for n_jobs in (1, 2):
            params, ari, error = gridsearch.perform(KKMeans, logComm_H, graphs, 2, n_jobs=n_jobs, n_gpu=0)
            self.assertEqual(list(params), [0.2, 0.5])
            self.assertGreater(max(ari), 0.8)

    def test_estimator_without_device(self):
        graphs, _ = StochasticBlockModel(40, 2, p_in=0.5, p_out=0.1).generate_graphs(2)
        gridsearch = ParallelByGraphs(adjusted_rand_score, [0.5])
        params, ari, error = gridsearch.perform(SpectralClustering_rubanov, logComm_H, graphs, 2, n_jobs=-1)
        self.assertGreater(max(ari), 0.8)


if __name__ == "__main__":
    unittest.main()
