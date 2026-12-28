from typing import Optional

import numpy as np
from scipy.cluster.hierarchy import linkage

from pygkernels.cluster.base import KernelEstimator, normalize_kernel


class KWard(KernelEstimator):
    """
    Ward clustering. The pair of clusters to merge is the one with the smallest
        dJ = (n_k * n_l)/(n_k + n_l) * (h_k - h_l)^T * K * (h_k - h_l)
    If several pairs are equally good, the choice between them depends on random_state.
    """

    name = "KWard"

    def __init__(self, n_clusters, device="cpu", random_state=None):
        """
        :param device: not used, everything is done on a CPU
        """
        super().__init__(n_clusters, device=device, random_state=random_state)

    def predict(self, K, A: Optional[np.array] = None):
        n = len(K)
        if self.n_clusters > n:
            raise ValueError(f"{n} nodes are not enough for {self.n_clusters} clusters")
        K, _ = normalize_kernel(K)
        order = np.random.RandomState(self.random_state).permutation(n)
        K = K[order][:, order]

        # K + cI adds c to dJ of every pair, so the order of merges is the same, and with c = -min(eigenvalue) all squared
        # distances are not negative
        c = max(0.0, -np.linalg.eigvalsh(K)[0])
        i, j = np.triu_indices(n, k=1)
        diagonal = np.diagonal(K)
        squared_distances = diagonal[i] + diagonal[j] - 2 * K[i, j] + 2 * c
        merges = linkage(np.sqrt(np.maximum(squared_distances, 0)), method="ward") if n > 1 else np.zeros((0, 4))

        clusters = {node: [node] for node in range(n)}
        for step, (k, l) in enumerate(merges[: n - self.n_clusters, :2].astype(int)):
            clusters[n + step] = clusters.pop(k) + clusters.pop(l)

        labels = np.zeros(n, dtype=np.int64)
        for cluster_idx, nodes in enumerate(clusters.values()):
            labels[order[nodes]] = cluster_idx
        return labels
