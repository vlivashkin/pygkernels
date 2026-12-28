import numpy as np
import torch


def _one_hot(labels, n_clusters, dtype=torch.float32):
    """
    :param labels: [n_trials, n], -1 if the node is not in any cluster
    :return: [n_trials, n_clusters, n]
    """
    n_trials, n = labels.shape
    U = torch.zeros((n_trials, n_clusters + 1, n), dtype=dtype, device=labels.device)
    U.scatter_(1, labels.masked_fill(labels < 0, n_clusters)[:, None], 1)
    return U[:, :n_clusters]


def _cluster_products(K, U):
    """
    With h_c the centroid of cluster c, i.e. the row of U divided by the size of the cluster
    :return: h_c^T K [n_trials, n_clusters, n], h_c^T K h_c [n_trials, n_clusters], sizes [n_trials, n_clusters]
    """
    sizes = U.sum(dim=2)
    hK = torch.matmul(U, K) / sizes.clamp_min(1)[:, :, None]
    hKh = torch.sum(U * hK, dim=2) / sizes.clamp_min(1)
    return hK, hKh, sizes


def _inertia(K, labels, n_clusters):
    """
    Sum over nodes of (h_c - e_i)^T K (h_c - e_i), where c is the cluster of node i
    :return: [n_trials]
    """
    _, hKh, sizes = _cluster_products(K, _one_hot(labels, n_clusters))
    return torch.sum(torch.diagonal(K).double()) - torch.sum((sizes * hKh).double(), dim=1)


def _modularity(A, labels):
    """
    Simplified version only for undirected graphs
    :param labels: [n] or [n_trials, n]
    """
    if labels.ndim == 1:
        return _modularity(A, labels[None])[0]
    A = A + torch.diag(torch.diagonal(A))  # a self-loop adds two to the degree of its node
    n_edges = torch.sum(A)
    degrees = torch.sum(A, dim=1)

    U = _one_hot(labels.long(), torch.max(labels).item() + 1, dtype=A.dtype)
    n_edges_in = torch.sum((torch.matmul(U, A) * U).double(), dim=(1, 2))
    n_edges_expected = torch.sum(torch.matmul(U, degrees).double() ** 2, dim=1) / n_edges
    return (n_edges_in - n_edges_expected) / n_edges


@torch.no_grad()
def kmeanspp(K, first_centroids, uniform):
    """
    k-means++ initialization for k-means
    :param K: symmetric kernel [n, n]
    :param first_centroids: [n_trials], numbers of nodes
    :param uniform: [n_trials, n_clusters - 1], random float64 numbers from 0 to 1 to choose the other centroids
    :return: numbers of nodes [n_trials, n_clusters]
    """
    diagonal = torch.diagonal(K)
    centroids, min_distances = [first_centroids], None
    for idx in range(uniform.shape[1]):
        last = centroids[-1]
        distances = diagonal[last][:, None] - 2 * K[last] + diagonal[None]  # squared distances
        min_distances = distances if min_distances is None else torch.minimum(min_distances, distances)
        cumulative = torch.cumsum(min_distances.clamp_min(0).double(), dim=1)
        # if all the distances are zero, there is no way to make different centroids, any node will do
        threshold = uniform[:, idx, None] * cumulative[:, -1:]
        centroids.append(torch.searchsorted(cumulative, threshold, right=True)[:, 0].clamp_max(K.shape[0] - 1))
    return torch.stack(centroids, dim=1)


@torch.no_grad()
def predict(K, init_labels, n_clusters: int, max_iter: int, A):
    """
    All trials of k-means at once
    :param K: symmetric kernel [n, n]
    :param init_labels: [n_trials, n], nodes with the same label make an initial centroid, -1 if the node is in none
    :return: labels [n_trials, n], inertia [n_trials], modularity [n_trials] or None, success [n_trials]
    """
    n_trials = init_labels.shape[0]
    labels = torch.full_like(init_labels, -1)
    success = torch.ones(n_trials, dtype=torch.bool, device=K.device)

    active, current = torch.arange(n_trials, device=K.device), init_labels
    for _ in range(max_iter):
        # squared distance from node i to centroid c without K[i, i], which is the same for all the clusters
        hK, hKh, _ = _cluster_products(K, _one_hot(current, n_clusters))
        current = (hKh[:, :, None] - 2 * hK).argmin(dim=1)

        converged = torch.all(labels[active] == current, dim=1)
        empty_cluster = torch.any(_one_hot(current, n_clusters).sum(dim=2) == 0, dim=1)
        labels[active] = current
        success[active[empty_cluster]] = False

        going_on = ~(converged | empty_cluster)
        active, current = active[going_on], current[going_on]
        if len(active) == 0:
            break

    inertia = _inertia(K, labels, n_clusters)
    modularity = _modularity(A, labels) if A is not None else None
    return labels, inertia, modularity, success


def iterative_predict(K, init_labels, n_clusters: int, max_iter: int, eps: float, random_state):
    """
    One trial. Nodes are moved one by one, so this is faster in numpy than on a GPU
    :param K: symmetric kernel [n, n]
    :param init_labels: [n], nodes with the same label make an initial centroid, -1 if the node is in none
    """
    n, diagonal = K.shape[0], np.diagonal(K)

    def products(labels):
        U = np.zeros((n_clusters, n))
        U[labels[labels >= 0], np.flatnonzero(labels >= 0)] = 1
        UK = U.dot(K)
        return UK, np.sum(UK * U, axis=1), np.sum(U, axis=1)

    # initialization
    UK, UKU, sizes = products(init_labels)
    sizes = np.maximum(sizes, 1)
    labels = np.argmin(UKU[:, None] / sizes[:, None] ** 2 - 2 * UK / sizes[:, None], axis=0)
    UK, UKU, sizes = products(labels)
    success = bool(np.all(sizes > 0))  # otherwise it's a bad start, rerun

    # iterative steps
    for _ in range(max_iter if success else 0):
        node_order = np.arange(n)
        random_state.shuffle(node_order)
        n_moves = 0
        for i in node_order:  # for each node
            own = labels[i]
            if sizes[own] == 1:  # the move would leave an empty cluster
                continue
            distances = UKU / sizes**2 - 2 * UK[:, i] / sizes + diagonal[i]
            ΔJ1 = sizes / (sizes + 1 + eps) * distances
            ΔJ1[own] = np.inf  # the node is there already
            k_star = np.argmin(ΔJ1)
            ΔJ2 = sizes[own] / (sizes[own] - 1 + eps) * distances[own]
            if ΔJ1[k_star] - ΔJ2 < 0:
                UKU[own] -= 2 * UK[own, i] - diagonal[i]
                UKU[k_star] += 2 * UK[k_star, i] + diagonal[i]
                UK[own] -= K[i]
                UK[k_star] += K[i]
                sizes[own] -= 1
                sizes[k_star] += 1
                labels[i] = k_star
                n_moves += 1

        if n_moves == 0:  # early stop
            break

    inertia = np.sum(diagonal) - np.sum(UKU / np.maximum(sizes, 1))
    return labels, inertia, success
