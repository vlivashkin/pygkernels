"""
Rows of a kernel for given nodes, without the matrix of all pairs of nodes. Undirected graphs only.

Ten measures count walks: K[s, v] = left[s] * right[v] * sum over k of weight(k) * (M^k)[v, s], where nothing is
negative. So nothing is subtracted, and a small entry is as precise as a large one: logarithms need that.

The sum ends by one of two rules, both hold for every entry:
- the last term is at most rtol / (k + 1) of the sum. For log-concave weights the rest is at most rtol of the entry;
- M takes averages (its rows add up to 1). Then the rest is between rest(k) * min and rest(k) * max of M^k.
Near the end of the range of a parameter the sum is endless in practice, and MAX_STEPS turns it into an error.
"""

import warnings
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.sparse import csr_array
from scipy.stats import poisson

MAX_STEPS = 1000000


@dataclass
class Walk:
    M: csr_array
    weight: Callable[[int], float]
    left: Optional[np.ndarray] = None
    right: Optional[np.ndarray] = None
    first: int = 0
    last: Optional[int] = None
    rest: Optional[Callable[[int], float]] = None
    log_factor: float = 0.0


def geometric(t):
    return dict(weight=lambda k: t**k, rest=lambda k: t ** (k + 1) / (1 - t))


def exponential(t):
    return dict(weight=lambda k: poisson.pmf(k, t), rest=lambda k: poisson.sf(k, t), first=int(np.ceil(t)))


def check_param(t, end=np.inf):
    if not 0 <= t < end:
        raise ValueError(f"Rows for given nodes: the parameter is out of range, 0 <= {t:.6g} < {end} must hold")


def check_graph(A):
    A = csr_array(A, dtype=np.float64)
    A.eliminate_zeros()
    if A.shape[0] != A.shape[1] or abs(A - A.T).sum() > 1e-12 * A.sum():
        raise ValueError("Rows for given nodes need an undirected graph, A must be symmetric")
    if A.nnz and A.data.min() < 0:
        raise ValueError("Rows for given nodes need weights of edges above zero")
    return A


def scale_rows(A, x):
    return csr_array((A.data * np.repeat(x, np.diff(A.indptr)), A.indices, A.indptr), A.shape)


def _sum_of_walks(walk, nodes, rtol):
    X = np.zeros((walk.M.shape[0], len(nodes)))
    X[nodes, np.arange(len(nodes))] = 1
    S = walk.weight(0) * X
    k = 0
    while k != walk.last:
        k += 1
        if k > MAX_STEPS:
            raise ValueError(f"No result after {MAX_STEPS} steps, the parameter is too near the end of its range")
        X = walk.M @ X
        term = walk.weight(k) * X
        S += term
        if walk.last is None and k % 4 == 0 and k >= walk.first:
            if np.all(term * ((k + 1) / rtol) <= S):
                break
            if walk.rest is not None:
                low, high, rest = X.min(axis=0), X.max(axis=0), walk.rest(k)
                if np.all(rest * (high - low) <= rtol * (S + rest * low)):
                    S += rest * (low + high) / 2
                    break
    if not np.all(np.isfinite(S)):
        raise ValueError("The sum over walks does not fit in float64, the parameter is too big")
    if walk.rest is not None and np.any(S.max(axis=0) - S.min(axis=0) <= 10 * rtol * S.max(axis=0)):
        warnings.warn("The walk is so long that all nodes have the same value up to rtol, their order has no meaning")
    return S


def rows(walk, nodes, rtol=1e-8, log=False, block=5e7):
    nodes = np.atleast_1d(np.arange(walk.M.shape[0])[nodes])
    size = max(1, int(block // walk.M.shape[0]))
    result = np.empty((len(nodes), walk.M.shape[0]))
    for start in range(0, len(nodes), size):
        part = nodes[start : start + size]
        K = _sum_of_walks(walk, part, rtol).T
        left = None if walk.left is None else walk.left[part][:, None]
        if log:
            with np.errstate(divide="ignore"):
                K = np.log(K) + walk.log_factor
                K = K if left is None else K + np.log(left)
                K = K if walk.right is None else K + np.log(walk.right)
        else:
            K = K * np.exp(walk.log_factor)
            K = K if left is None else K * left
            K = K if walk.right is None else K * walk.right
        result[start : start + size] = K
    return result
