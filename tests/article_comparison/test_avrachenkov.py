"""
Konstantin Avrachenkov, Pavel Chebotarev, Dmytro Rubanov: Kernels on Graphs as Proximity Measures
https://hal.inria.fr/hal-01647915/document
"""

import json
import logging
import os
import unittest
from abc import ABC
from os.path import join as pj

import networkx as nx
import networkx.readwrite.json_graph as jg
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from pygkernels import util
from pygkernels.cluster import SpectralClustering_rubanov
from pygkernels.data import Samples
from pygkernels.measure import (
    scaler,
    logKatz_H,
    logComm_H,
    logHeat_H,
    logFor_H,
    logPPR_H,
    logNHeat_H,
    ModifPPR_H,
    HeatPR_H,
    Kernel,
)
from pygkernels.score import FC
from tests.article_comparison._kernel_rubanov import (
    Katz_R,
    Estrada_R,
    Heat_R,
    RegularizedLaplacian_R,
    logPPR_R,
    logModifPPR_R,
    logHeatPR_R,
)


class logModifPPR(Kernel):  # the distances of logPPR, but spectral clustering takes the matrix
    name, _parent_kernel_class = "logModifPPR", ModifPPR_H


class logHeatPR(Kernel):  # the distances of logNHeat
    name, _parent_kernel_class = "logHeatPR", HeatPR_H


class TestNewMeasuresEqualuty(unittest.TestCase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        util.configure_logging()
        self.graph = Samples.diploma_matrix

    def test_katz(self):
        walk = logKatz_H(self.graph)
        katz = Katz_R(self.graph)
        for param in scaler.Rho(self.graph).scale_list(np.linspace(0.1, 0.9, 50)):
            self.assertTrue(
                np.allclose(walk.get_K(param).ravel(), katz.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )

    def test_estrada(self):
        comm = logComm_H(self.graph)
        estrada = Estrada_R(self.graph)
        for param in scaler.Fraction().scale_list(np.linspace(0.1, 0.7, 50)):
            self.assertTrue(
                np.allclose(comm.get_K(param).ravel(), estrada.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )

    def test_heat(self):
        heat = logHeat_H(self.graph)
        heat_rubanov = Heat_R(self.graph)
        for param in scaler.Fraction().scale_list(np.linspace(0.1, 0.7, 50)):
            self.assertTrue(
                np.allclose(heat.get_K(param).ravel(), heat_rubanov.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )

    def test_regularized_laplacian(self):
        forest = logFor_H(self.graph)
        reg_laplacian = RegularizedLaplacian_R(self.graph)
        for param in scaler.Fraction().scale_list(np.linspace(0.1, 0.9, 50)):
            self.assertTrue(
                np.allclose(forest.get_K(param).ravel(), reg_laplacian.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )

    def test_logPPR(self):
        logppr = logPPR_H(self.graph)
        ppr_rubanov = logPPR_R(self.graph)
        for param in scaler.Linear().scale_list(np.linspace(0.0, 1.0, 50)[1:-1]):
            self.assertTrue(
                np.allclose(logppr.get_K(param).ravel(), ppr_rubanov.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )

    def test_logModifPPR(self):
        logppr = logModifPPR(self.graph)
        ppr_rubanov = logModifPPR_R(self.graph)
        for param in scaler.Linear().scale_list(np.linspace(0.0, 0.9, 50)[1:-1]):
            self.assertTrue(
                np.allclose(logppr.get_K(param).ravel(), ppr_rubanov.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )

    def test_logHeatPPR(self):
        logppr = logHeatPR(self.graph)
        ppr_rubanov = logHeatPR_R(self.graph)
        for param in scaler.Fraction().scale_list(np.linspace(0.0, 0.7, 50)[1:-1]):
            self.assertTrue(
                np.allclose(logppr.get_K(param).ravel(), ppr_rubanov.get_K(param).ravel(), atol=0.0001),
                f"error in param={param:0.3f}",
            )


class TestCompetition(unittest.TestCase, ABC):
    def __init__(self, atol, *args, **kwargs):
        super().__init__(*args, **kwargs)
        util.configure_logging()
        self.atol = atol

    @staticmethod
    def _load_graphs(filename, sizes):
        folder = os.path.dirname(os.path.abspath(__file__))
        with open(pj(folder, filename), "r") as fp:
            DATA = json.load(fp)
        R_COMMS = np.array(sum(([i] * size for i, size in enumerate(sizes)), []))
        GS = [jg.node_link_graph(d, edges="links") for d in DATA["GS"]]
        return [(np.array(np.array(nx.adjacency_matrix(g).todense())), R_COMMS) for g in GS]

    def _calc_score(self, measure, params):
        results = []
        for param in tqdm(params, total=len(params), desc=measure.name):

            def whole_kmeans_run(A, y_true):
                mg = measure(A)
                try:
                    K = mg.get_K(param)
                    y_pred = SpectralClustering_rubanov(2).fit_predict(K)
                    return FC(y_true, y_pred)
                except:
                    return np.nan

            param_results = Parallel(n_jobs=-1)(delayed(whole_kmeans_run)(A, y_true) for (A, y_true) in self.graphs)
            results.append(param_results)

        best_error = np.mean(np.nanmin(results, axis=0))  # the best param of each graph, as in the paper

        # logging results for report
        logging.info(f"{measure.name}; Min error: {best_error:0.4f}")

        return best_error

    def _compare(self, measure, params, error_true):
        error_test = self._calc_score(measure, params)
        diff = error_test - error_true

        # logging results for report
        logging.info(f"{measure.name}; Min error: {error_test:0.4f}, true={error_true:0.4f}, diff={diff:0.4f}")
        self.assertTrue(
            np.isclose(error_test, error_true, atol=self.atol),
            f"Test {error_test:0.4f} != True {error_true:0.4f}, diff={diff:0.4f}",
        )


class BalancedModel(TestCompetition):
    """Fig. 1"""

    def __init__(self, *args, **kwargs):
        super().__init__(0.002, *args, **kwargs)  # error bars in paper: 0.002
        util.configure_logging()

    @classmethod
    def setUpClass(cls):
        cls.graphs = cls._load_graphs("sample_graphs/Graphs_g100_100x100.json", np.array([100, 100]))

    def test_logKatz(self):
        self._compare(logKatz_H, params=np.linspace(0, 0.08, 21)[1:-1], error_true=0.0072)

    def test_logComm(self):
        self._compare(logComm_H, params=np.linspace(0, 0.3, 21)[1:-1], error_true=0.0084)

    def test_logHeat(self):
        self._compare(logHeat_H, params=np.linspace(0, 1.5, 21)[1:-1], error_true=0.0064)

    def test_logNHeat(self):
        self._compare(logNHeat_H, params=np.linspace(0, 20, 21)[1:-1], error_true=0.0066)

    def test_logFor(self):
        self._compare(logFor_H, params=np.linspace(0, 20, 21)[1:-1], error_true=0.0072)

    def test_logPPR(self):
        self._compare(logPPR_H, params=np.linspace(0, 1, 21)[1:-1], error_true=0.0073)

    def test_logModifPPR(self):
        self._compare(logModifPPR, params=np.linspace(0, 1, 21)[1:-1], error_true=0.0072)

    def test_logHeatPR(self):
        self._compare(logHeatPR, params=np.linspace(0, 20, 21)[1:-1], error_true=0.0074)


class TestUnbalancedModel(TestCompetition):
    """Fig. 2"""

    def __init__(self, *args, **kwargs):
        super().__init__(0.006, *args, **kwargs)  # error bars in paper: 0.006

    @classmethod
    def setUpClass(cls):
        cls.graphs = cls._load_graphs("sample_graphs/Graphs_g100_50x150.json", np.array([50, 150]))

    def test_logKatz(self):
        self._compare(logKatz_H, params=np.linspace(0, 0.08, 21)[1:-1], error_true=0.012)

    def test_logComm(self):
        self._compare(logComm_H, params=np.linspace(0, 0.3, 21)[1:-1], error_true=0.011)

    def test_logHeat(self):
        self._compare(logHeat_H, params=np.linspace(0, 1.5, 21)[1:-1], error_true=0.0262)

    def test_logNHeat(self):
        self._compare(logNHeat_H, params=np.linspace(0, 20, 21)[1:-1], error_true=0.009)

    def test_logFor(self):
        self._compare(logFor_H, params=np.linspace(0, 20, 21)[1:-1], error_true=0.026)

    def test_logPPR(self):
        self._compare(logPPR_H, params=np.linspace(0, 1, 21)[1:-1], error_true=0.021)

    def test_logModifPPR(self):
        self._compare(logModifPPR, params=np.linspace(0, 1, 21)[1:-1], error_true=0.022)

    def test_logHeatPR(self):
        self._compare(logHeatPR, params=np.linspace(0, 20, 21)[1:-1], error_true=0.021)


if __name__ == "__main__":
    unittest.main()
