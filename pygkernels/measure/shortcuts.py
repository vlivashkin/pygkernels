from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_array, issparse
from sklearn.utils import deprecated


@deprecated()
def normalize(dm):
    return dm / dm.std() if dm.std() != 0 else dm


def get_dense(A):
    A = A.toarray() if issparse(A) else np.asarray(A)
    return A.astype(np.float64) if A.dtype.kind in "ub" else A


def read_graph(A):
    if not hasattr(A, "nodes"):
        A = csr_array(A) if issparse(A) else get_dense(A)
        return A, range(A.shape[0])
    if A.is_directed():
        raise ValueError("The graph is directed. Give an undirected one, or a matrix to a measure of directed edges")
    return csr_array(nx.to_scipy_sparse_array(A, dtype=np.float64)), list(A)


def find_nodes(names, nodes):
    if isinstance(names, range) or isinstance(nodes, slice):
        return np.atleast_1d(np.arange(len(names))[nodes])
    index = {name: i for i, name in enumerate(names)}
    single = isinstance(nodes, (str, int)) or (isinstance(nodes, Hashable) and nodes in index)
    nodes = [nodes] if single else list(nodes)
    missing = [name for name in nodes if name not in index]
    if missing:
        raise KeyError(f"There are no nodes {missing[:5]} in the graph")
    return np.array([index[name] for name in nodes], dtype=int)


def largest(row, k, skip):
    if k == 0:
        return np.empty(0, dtype=int)
    others = np.delete(row, skip)
    bound = np.partition(others, len(others) - k)[len(others) - k]
    found = np.flatnonzero(row >= bound)
    found = found[found != skip]
    return found[np.argsort(-row[found], kind="stable")[:k]]


def get_D(A):
    """
    Degree matrix
    """
    return np.diag(np.sum(A, axis=0))


def get_L(A):
    """
    Ordinary (or combinatorial) Laplacian matrix.
    L = D - A
    """
    return get_D(A) - A


def get_normalized_L(A):
    """
    Normalized Laplacian matrix.
    L = D^{-1/2}*L*D^{-1/2}
    """
    D = get_D(A)
    L = get_L(A)
    D_12 = np.linalg.inv(np.sqrt(D))
    return D_12.dot(L).dot(D_12)


def get_P(A):
    """
    Markov matrix.
    P = D^{-1}*A
    """
    D = get_D(A)
    return np.linalg.inv(D).dot(A)


def expm_shifted(M, shift=0.0):
    size = M.shape[0]
    norm = np.max(np.sum(np.abs(M), axis=1))
    if np.any(M < 0) or not np.isfinite(norm):
        return expm(M - shift * np.eye(size))
    n_squarings = int(np.ceil(max(np.log2(size), np.log2(max(norm, 1e-300)) + 4)))
    M = M / 2.0**n_squarings
    K, M_k = np.eye(size), np.eye(size)
    for k in range(1, 12):
        M_k = M_k.dot(M) / k
        K += M_k
    K *= np.exp(-shift / 2.0**n_squarings)
    for _ in range(n_squarings):
        K = K.dot(K)
    return K


def ewlog(K):
    """
    logK = element-wise log(K)
    """
    mask = K <= 0
    logK = np.log(np.where(mask, 1, K))
    logK[mask] = -np.inf
    return logK


def K_to_D(K):
    """
    D = (k * 1^T + 1 * k^T - K - K^T) / 2
    k = diag(K)
    """
    size = K.shape[0]
    k = np.diagonal(K).reshape(-1, 1)
    i = np.ones((size, 1))
    return 0.5 * ((k.dot(i.transpose()) + i.dot(k.transpose())) - K - K.transpose())


def D_to_K(D):
    """
    K = -1/2 H*D*H
    H = I - E/n
    """
    size = D.shape[0]
    I, E = np.eye(size), np.ones((size, size))
    H = I - (E / size)
    K = -0.5 * H.dot(D).dot(H)
    return K


def combine_kernels(kernels, weights=None):
    """
    Weighted sum of kernels on the same nodes: of a graph and of other data about its nodes, or of several graphs.
    Every kernel is centred, which does not change its distances, and divided by its trace. Then the mean distance
    between nodes is the same in all of them, and the weights can be compared
    """
    weights = np.ones(len(kernels)) if weights is None else weights
    assert len(weights) == len(kernels)
    result = 0
    for K, weight in zip(kernels, weights):
        K = K - K.mean(axis=0) - K.mean(axis=1, keepdims=True) + K.mean()
        result = result + weight * K / np.trace(K)
    return result
