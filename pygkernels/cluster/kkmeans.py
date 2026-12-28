import warnings
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from pygkernels.cluster import _kkmeans_pytorch as _backend
from pygkernels.cluster.base import KernelEstimator


class KMeans_Fouss(KernelEstimator, ABC):
    EPS = 10**-10
    INIT_NAMES = ["one", "all", "k-means++"]

    def __init__(
        self,
        n_clusters,
        n_init=10,
        max_rerun=5,
        max_iter=100,
        init="k-means++",
        init_measure="modularity",
        random_state=42,
        device=None,
    ):
        super().__init__(n_clusters, random_state=random_state, device=device)

        self.n_init = n_init
        self.max_rerun = max_rerun
        self.max_iter = max_iter
        self.init = init
        self.init_measure = init_measure

    def _init_simple(self, K, init, random_state):
        n = K.shape[0]
        q_idx = np.arange(n)
        random_state.shuffle(q_idx)

        h = np.zeros((self.n_clusters, n), dtype=np.float64)
        if init == "one":  # one: choose one node for each cluster
            for i in range(self.n_clusters):
                h[i, q_idx[i]] = 1.0
        elif init == "all":  # all: choose (almost) all nodes to clusters
            nodes_per_cluster = n // self.n_clusters
            for i in range(self.n_clusters):
                for j in range(i * nodes_per_cluster, (i + 1) * nodes_per_cluster):
                    h[i, q_idx[j]] = 1.0 / nodes_per_cluster
        else:
            raise NotImplementedError()
        return h

    def _init_h(self, K: np.array, init: str, random_state: np.random.RandomState):
        if init in ["one", "all"]:
            h = self._init_simple(K, init, random_state)
        elif init == "k-means++":
            h = _backend.kmeanspp(K, self.n_clusters, random_state, device=self.device)
        else:
            raise NotImplementedError()
        return h

    def _quality(self, trial):
        if self.init_measure == "inertia":
            return -trial["inertia"]
        elif self.init_measure == "modularity":
            return trial["modularity"]
        else:
            raise NotImplementedError(f"wrong init_measure: {self.init_measure}")

    def _predict_successful_once(self, K: np.array, init_idx: int, init: str, A: Optional[np.array] = None):
        """
        Repeat the trial until every cluster has nodes, but not more than max_rerun times
        """
        random_state = np.random.RandomState(None if self.random_state is None else self.random_state + init_idx)
        for _ in range(self.max_rerun):
            labels, inertia, modularity, success = self._predict_once(K, init, random_state, A=A)
            if success:
                break
        return {
            "labels": labels,
            "inertia": float(inertia),
            "modularity": float(modularity) if modularity is not None else None,
            "init": init,
            "success": success,
        }

    @abstractmethod
    def _predict_once(self, K: np.array, init: str, random_state, A: Optional[np.array] = None):
        pass

    def predict(self, K, explicit=False, A: Optional[np.array] = None):
        """
        :param K: kernel matrix, all values have to be finite
        :param explicit: return a list with the results of all trials instead of labels of the best one
        :param A: adjacency matrix, needed to choose the best trial if init_measure="modularity"
        """
        K = np.asarray(K, dtype=np.float64)
        if not np.all(np.isfinite(K)):
            raise ValueError("K contains NaN or infinity")
        if A is not None:
            A = np.asarray(A, dtype=np.float32)
        elif self.init_measure == "modularity" and not explicit:
            raise ValueError('init_measure="modularity" needs the adjacency matrix: predict(K, A=A)')

        init_names = self.INIT_NAMES if self.init == "any" else [self.init]
        trials = [self._predict_successful_once(K, i, init, A=A) for init in init_names for i in range(self.n_init)]
        if explicit:
            return trials

        successful = [trial for trial in trials if trial["success"]]
        if len(successful) == 0:
            warnings.warn(f"Every trial left fewer than {self.n_clusters} clusters", ConvergenceWarning)
        return max(successful or trials, key=self._quality)["labels"]


class KKMeans(KMeans_Fouss):
    """Kernel K-means clustering
    Reference
    ---------
    Francois Fouss, Marco Saerens, Masashi Shimbo
    Algorithms and Models for Network Data and Link Analysis
    Algorithm 7.2: Simple kernel k-means clustering of nodes
    """

    name = "KKMeans"

    def _predict_once(self, K: np.array, init: str, random_state, A: Optional[np.array] = None):
        h_init = self._init_h(K, init, random_state)
        labels, inertia, modularity, is_ok = _backend.predict(K, h_init, self.max_iter, A, device=self.device)
        return labels, inertia, modularity, is_ok


class KKMeans_iterative(KMeans_Fouss):
    """Kernel K-means clustering
    Reference
    ---------
    Francois Fouss, Marco Saerens, Masashi Shimbo
    Algorithms and Models for Network Data and Link Analysis
    Algorithm 7.3: Simple iterative kernel k-means clustering of nodes
    """

    name = "KKMeans_iterative"

    def _predict_once(self, K: np.array, init: str, random_state, A: Optional[np.array] = None):
        h_init = self._init_h(K, init, random_state)
        labels, inertia, modularity, is_ok = _backend.iterative_predict(
            K, h_init, self.max_iter, self.EPS, A, random_state, device=self.device
        )
        return labels, inertia, modularity, is_ok
