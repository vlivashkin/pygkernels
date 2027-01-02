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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import numpy as np
from joblib import effective_n_jobs
from scipy.sparse import csr_array
from scipy.stats import poisson

MAX_STEPS = 1000000
EDGES_IN_PART = 100000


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


def _split(M, n):
    cut = np.searchsorted(M.indptr, np.linspace(0, M.nnz, n + 1)[1:-1])
    cut = np.unique(np.concatenate([[0], cut, [M.shape[0]]]))
    parts = []
    for start, end in zip(cut, cut[1:]):
        edges = slice(M.indptr[start], M.indptr[end])
        indptr = M.indptr[start : end + 1] - M.indptr[start]
        part = csr_array((M.data[edges], M.indices[edges], indptr), (end - start, M.shape[1]))
        parts.append((slice(start, end), part))
    return parts


def _step(part, X, X_next, S, weight, bound):
    nodes, M = part
    term = M @ X
    X_next[nodes] = term
    low, high = (term.min(axis=0), term.max(axis=0)) if bound else (None, None)
    term *= weight
    S[nodes] += term
    return bool(bound) and np.all(term * bound <= S[nodes]), low, high


def _sum_of_walks(walk, nodes, rtol, parts, run):
    X = np.zeros((walk.M.shape[0], len(nodes)))
    X[nodes, np.arange(len(nodes))] = 1
    X_next = np.empty_like(X)
    S = walk.weight(0) * X
    k = 0
    while k != walk.last:
        k += 1
        if k > MAX_STEPS:
            raise ValueError(f"No result after {MAX_STEPS} steps, the parameter is too near the end of its range")
        check = walk.last is None and k % 4 == 0 and k >= walk.first
        step = dict(X=X, X_next=X_next, S=S, weight=walk.weight(k), bound=(k + 1) / rtol if check else 0)
        small, low, high = zip(*run(partial(_step, **step), parts))
        X, X_next = X_next, X
        if check:
            if all(small):
                break
            if walk.rest is not None:
                low, high, rest = np.min(low, axis=0), np.max(high, axis=0), walk.rest(k)
                if np.all(rest * (high - low) <= rtol * (S + rest * low)):
                    S += rest * (low + high) / 2
                    break
    if not np.all(np.isfinite(S)):
        raise ValueError("The sum over walks does not fit in float64, the parameter is too big")
    if walk.rest is not None and np.any(S.max(axis=0) - S.min(axis=0) <= 10 * rtol * S.max(axis=0)):
        warnings.warn("The walk is so long that all nodes have the same value up to rtol, their order has no meaning")
    return S


def rows(walk, nodes, rtol=1e-8, log=False, n_jobs=1, block=5e7):
    n_jobs = effective_n_jobs(n_jobs)
    if n_jobs == 1:
        return _rows(walk, nodes, rtol, log, block, _split(walk.M, 1), map)
    parts = min(4 * n_jobs, walk.M.nnz // EDGES_IN_PART + 1)
    with ThreadPoolExecutor(n_jobs) as pool:
        return _rows(walk, nodes, rtol, log, block, _split(walk.M, parts), pool.map)


def _rows(walk, nodes, rtol, log, block, parts, run):
    nodes = np.atleast_1d(np.arange(walk.M.shape[0])[nodes])
    size = max(1, int(block // walk.M.shape[0]))
    result = np.empty((len(nodes), walk.M.shape[0]))
    for start in range(0, len(nodes), size):
        part = nodes[start : start + size]
        K = _sum_of_walks(walk, part, rtol, parts, run).T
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
