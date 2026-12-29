import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from pygkernels.cluster import KKMeans, SpectralClustering_rubanov
from pygkernels.data import StochasticBlockModel
from pygkernels.measure import logComm_H, SCCT_H
from pygkernels.scenario import ParallelByGraphs, choose_param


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


class TestChooseParam(unittest.TestCase):
    def test_dense_and_sparse_clusters(self):
        for kernel_class, p_in, p_out in ((logComm_H, 0.5, 0.1), (SCCT_H, 0.5, 0.1), (SCCT_H, 0.1, 0.5)):
            (A, y_true), = StochasticBlockModel(40, 2, p_in=p_in, p_out=p_out).generate_graphs(1)[0]
            kernel, estimator = kernel_class(A), KKMeans(2, init_measure="likelihood", device="cpu")
            y_pred, param = choose_param(estimator, kernel)
            self.assertGreater(adjusted_rand_score(y_true, y_pred), 0.8)
            # the same by hand
            self.assertEqual(list(estimator.predict(kernel.get_K(param), A=A)), list(y_pred))

    def test_points_without_kernel(self):
        (A, y_true), = StochasticBlockModel(40, 2, p_in=0.5, p_out=0.1).generate_graphs(1)[0]
        kernel, estimator = SCCT_H(A), KKMeans(2, device="cpu")
        get_K, bad = kernel.get_K, kernel.scaler.scale(0.2)
        kernel.get_K = lambda param: np.full(A.shape, np.nan) if param == bad else get_K(param)
        self.assertEqual(choose_param(estimator, kernel, [0.2, 0.8])[1], kernel.scaler.scale(0.8))
        with self.assertRaises(ValueError):
            choose_param(estimator, kernel, [0.2])


if __name__ == "__main__":
    unittest.main()
