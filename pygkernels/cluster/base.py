import os
import subprocess
import uuid
from abc import abstractmethod, ABC
from os.path import join as pj
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClusterMixin


class KernelEstimator(BaseEstimator, ClusterMixin, ABC):
    def __init__(self, n_clusters, random_state=None, device=None):
        self.n_clusters = n_clusters
        self.random_state = random_state
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda:0"
            else:
                self.device = "cpu"
            print(f"Auto chosen device: {self.device}")
        else:
            self.device = device

    def fit(self, K, y=None, sample_weight=None, A: Optional[np.array] = None):
        self.labels_ = self.predict(K, A=A)
        return self

    @abstractmethod
    def predict(self, K, A: Optional[np.array] = None):
        pass

    def fit_predict(self, X, y=None, A: Optional[np.array] = None):
        self.fit(X, y, A=A)
        return self.labels_


class REstimatorWrapper(KernelEstimator, ABC):
    RSCRIPT_ROOT_PATH = pj(os.path.dirname(os.path.abspath(__file__)), "r")

    def _predict(self, K, script_name):
        temp_name = f"{uuid.uuid4()}.csv"
        np.savetxt(temp_name, K, delimiter=",")
        try:
            subprocess.check_output(
                [
                    "Rscript",
                    "--vanilla",
                    pj(REstimatorWrapper.RSCRIPT_ROOT_PATH, script_name),
                    temp_name,
                    str(self.n_clusters),
                ],
                timeout=60,
            )
            result = list(pd.read_csv(temp_name + "_result.csv")["x"])
        finally:
            os.remove(temp_name)
            os.remove(temp_name + "_result.csv")
        return result


def normalize_kernel(K: np.array):
    """
    Symmetric centered kernel with values from -1 to 1. Kernel k-means and Ward see a kernel only through distances
        K[i, i] + K[j, j] - K[i, j] - K[j, i],
    and here they are the same as in K up to a common factor. Clustering uses float32, where a big constant part of K
    hides the difference between nodes, and values greater than 10^38 are infinite.
    :return: normalized kernel in float64, factor to get the distances of K
    """
    K = np.asarray(K, dtype=np.float64)
    if not np.all(np.isfinite(K)):
        raise ValueError("K contains NaN or infinity")
    n, max_value = K.shape[0], np.max(np.abs(K))
    if max_value == 0:
        return K, 1.0
    K = K / max_value
    K = (K + K.T) / 2
    mean = np.mean(K, axis=0, keepdims=True)
    K = K - mean - mean.T + np.mean(mean)
    max_centered = np.max(np.abs(K))
    if max_centered <= n * np.finfo(np.float64).eps:  # all distances are zero, the rest is rounding
        return np.zeros_like(K), 1.0
    return K / max_centered, max_value * max_centered


def torch_func(func):
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            args = [
                torch.from_numpy(x).float().to(kwargs["device"])
                if type(x) in [np.ndarray, np.memmap] and x.dtype in [np.float32, np.float64]
                else x
                for x in args
            ]
            results = func(*args, **kwargs)
            if type(results) == tuple:
                results = tuple(x.cpu().numpy() if type(x) == torch.Tensor else x for x in results)
            else:
                results = results.cpu().numpy() if type(results) == torch.Tensor else results
        return results

    return wrapper
