import warnings
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

from pygkernels import score
from pygkernels.cluster import _kkmeans_pytorch as _backend
from pygkernels.cluster.base import KernelEstimator, normalize_kernel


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

    def _to_device(self, x: np.array, dtype=None):
        return torch.from_numpy(np.asarray(x)).to(self.device, dtype)

    def _init_labels(self, K: np.array, init: str, random_states: list):
        """
        Start of every trial: nodes with the same label make an initial centroid, -1 if the node is in none
        :return: [n_trials, n]
        """
        n, trials = K.shape[0], np.arange(len(random_states))
        labels = np.full((len(trials), n), -1, dtype=np.int64)
        if init in ["one", "all"]:
            # one: choose one node for each cluster; all: choose (almost) all nodes to clusters
            nodes_per_cluster = 1 if init == "one" else n // self.n_clusters
            for trial, random_state in enumerate(random_states):
                q_idx = np.arange(n)
                random_state.shuffle(q_idx)
                q_idx = q_idx[: nodes_per_cluster * self.n_clusters]
                labels[trial, q_idx] = np.arange(len(q_idx)) // nodes_per_cluster
        elif init == "k-means++":
            draws = [(x.randint(n), x.random_sample(self.n_clusters - 1)) for x in random_states]
            first_centroids, uniform = [self._to_device(np.array(x)) for x in zip(*draws)]
            centroids = _backend.kmeanspp(self._to_device(K, torch.float32), first_centroids, uniform)
            labels[trials[:, None], centroids.cpu().numpy()] = np.arange(self.n_clusters)
        else:
            raise NotImplementedError()
        return labels

    def _quality(self, trial):
        if self.init_measure == "inertia":
            return -trial["inertia"]
        elif self.init_measure == "modularity":
            return trial["modularity"]
        else:
            raise NotImplementedError(f"wrong init_measure: {self.init_measure}")

    def _predict_trials(self, K: np.array, init: str, A: Optional[np.array] = None):
        """
        n_init trials. If a cluster is left without nodes, the trial is repeated, but not more than max_rerun times
        """
        random_states = [
            np.random.RandomState(None if self.random_state is None else self.random_state + idx)
            for idx in range(self.n_init)
        ]
        trials = [{"success": False} for _ in range(self.n_init)]
        for _ in range(self.max_rerun):
            to_run = [idx for idx, trial in enumerate(trials) if not trial["success"]]
            if len(to_run) == 0:
                break
            results = self._predict_once(K, init, [random_states[idx] for idx in to_run], A=A)
            for idx, labels, inertia, modularity, success in zip(to_run, *results):
                trials[idx] = {
                    "labels": labels,
                    "inertia": float(inertia),
                    "modularity": float(modularity) if modularity is not None else None,
                    "init": init,
                    "success": bool(success),
                }
        return trials

    @abstractmethod
    def _predict_once(self, K: np.array, init: str, random_states: list, A: Optional[np.array] = None):
        """
        One trial for every random state
        :return: lists of labels, inertia, modularity, success
        """
        pass

    def predict(self, K, explicit=False, A: Optional[np.array] = None):
        """
        :param K: kernel matrix, all values have to be finite
        :param explicit: return a list with the results of all trials instead of labels of the best one
        :param A: adjacency matrix, needed to choose the best trial if init_measure="modularity"
        """
        K, scale = normalize_kernel(K)
        if self.n_clusters > K.shape[0]:
            raise ValueError(f"{K.shape[0]} nodes are not enough for {self.n_clusters} clusters")
        if A is not None:
            A = np.asarray(A, dtype=np.float32)
        elif self.init_measure == "modularity" and not explicit:
            raise ValueError('init_measure="modularity" needs the adjacency matrix: predict(K, A=A)')

        init_names = self.INIT_NAMES if self.init == "any" else [self.init]
        trials = [trial for init in init_names for trial in self._predict_trials(K, init, A=A)]
        for trial in trials:
            trial["inertia"] *= scale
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

    def _predict_once(self, K: np.array, init: str, random_states: list, A: Optional[np.array] = None):
        init_labels = self._init_labels(K, init, random_states)
        labels, inertia, modularity, success = _backend.predict(
            self._to_device(K, torch.float32),
            self._to_device(init_labels),
            self.n_clusters,
            self.max_iter,
            self._to_device(A) if A is not None else None,
        )
        modularity = modularity.tolist() if modularity is not None else [None] * len(random_states)
        return labels.cpu().numpy(), inertia.tolist(), modularity, success.tolist()


class KKMeans_iterative(KMeans_Fouss):
    """Kernel K-means clustering
    Reference
    ---------
    Francois Fouss, Marco Saerens, Masashi Shimbo
    Algorithms and Models for Network Data and Link Analysis
    Algorithm 7.3: Simple iterative kernel k-means clustering of nodes
    """

    name = "KKMeans_iterative"

    def _predict_once(self, K: np.array, init: str, random_states: list, A: Optional[np.array] = None):
        results = []
        for init_labels, random_state in zip(self._init_labels(K, init, random_states), random_states):
            labels, inertia, success = _backend.iterative_predict(
                K, init_labels, self.n_clusters, self.max_iter, self.EPS, random_state
            )
            modularity = score.modularity(A, labels) if A is not None else None
            results.append((labels, inertia, modularity, success))
        return zip(*results)
