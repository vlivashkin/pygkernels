from abc import ABC
from functools import cached_property

import numpy as np
from scipy.sparse import csr_array, diags_array

from pygkernels.measure import scaler
from . import shortcuts as h
from . import walk as w


class Kernel(ABC):
    EPS = 10**-10
    name, _default_scaler = None, None
    _parent_distance_class, _parent_kernel_class = None, None

    def __init__(self, A: np.ndarray, **parent_params):
        assert not (self._parent_distance_class and self._parent_kernel_class)
        assert not parent_params or self._parent_distance_class or self._parent_kernel_class
        A, self.nodes = h.read_graph(A)
        self._parent_kernel, self._parent_distance = None, None
        if self._parent_distance_class:
            self._parent_distance = self._parent_distance_class(A, **parent_params)
            self._default_scaler = self._parent_distance._default_scaler
        elif self._parent_kernel_class:
            self._parent_kernel = self._parent_kernel_class(A, **parent_params)
            self._default_scaler = self._default_scaler or self._parent_kernel._default_scaler
        self.scaler: scaler.Scaler = self._default_scaler(A)
        self._A = A

    @cached_property
    def A(self):
        return h.get_dense(self._A)

    @cached_property
    def _graph(self):
        return w.check_graph(self._A)

    @cached_property
    def _degrees(self):
        d = self._graph.sum(axis=1)
        if np.any(d == 0):
            raise ValueError("There are nodes without edges")
        return d

    def _get_walk(self, param):
        return None

    def _iter_rows(self, param, nodes, rtol, n_jobs):
        kernel, log = (self._parent_kernel, True) if self._parent_kernel else (self, False)
        walk = kernel._get_walk(param)
        if walk is None:
            return [(slice(None), self.get_K(param)[nodes])]
        return w.rows(walk, nodes, rtol, log, n_jobs)

    def get_rows(self, param, nodes, rtol=1e-8, n_jobs=1):
        nodes = h.find_nodes(self.nodes, nodes)
        result = np.empty((len(nodes), len(self.nodes)))
        for part, K in self._iter_rows(param, nodes, rtol, n_jobs):
            result[part] = K
        return result

    def nearest(self, param, nodes, k=10, rtol=1e-8, n_jobs=1):
        nodes = h.find_nodes(self.nodes, nodes)
        k = min(k, len(self.nodes) - 1)
        found, values = np.empty((len(nodes), k), dtype=int), np.empty((len(nodes), k))
        for part, K in self._iter_rows(param, nodes, rtol, n_jobs):
            for i, row in enumerate(K, part.start or 0):
                found[i] = h.largest(row, k, nodes[i])
                values[i] = row[found[i]]
        names = found if isinstance(self.nodes, range) else [[self.nodes[i] for i in row] for row in found]
        return names, values

    def get_K(self, param):
        if self._parent_distance:  # use D -> K transform
            D = self._parent_distance.get_D(param)
            return h.D_to_K(D)
        elif self._parent_kernel:  # use element-wise log transform
            return self._parent_kernel.get_logK(param)
        else:
            raise NotImplementedError()

    def get_logK(self, param):
        return h.ewlog(self.get_K(param))


class SpectralKernel(Kernel, ABC):
    """
    Kernels f(M), M is symmetric. If the largest value of f is much bigger than the others, then
        K_ij = f_1 w_i w_j (1 + R_ij),  R is small,
    where w is the leading eigenvector of M. Rounding of K loses R, and with it the clusters. The other factors do not
    change the distances in log(K), nor in K itself if w is constant, so in this case they are left out.
    """

    SMALL = 0.1

    def _get_M(self):
        return self.A

    def _get_ratio(self, t, values, leading):  # f(values) / f(leading)
        return np.exp(t * (values - leading))

    @cached_property
    def _eigh(self):
        return np.linalg.eigh(self._get_M().astype(np.float64))

    def _get_small_R(self, t):
        if not np.array_equal(self.A, self.A.T):
            return None
        values, vectors = self._eigh
        with np.errstate(all="ignore"):  # not a connected graph, or t is too big
            V = vectors[:, :-1] / vectors[:, -1:]
            R = (V * self._get_ratio(t, values[:-1], values[-1])).dot(V.T)
        return R if np.all(np.abs(R) < self.SMALL) else None

    def get_logK(self, t):
        R = self._get_small_R(t)
        return super().get_logK(t) if R is None else np.log1p(R)


class CT_H(Kernel):
    name, _default_scaler = "CT", scaler.Linear

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.K_CT = np.linalg.pinv(h.get_L(self.A.astype(np.float64)), rtol=None)  # numpy's own tolerance, n * eps

    def get_K(self, param=None):
        return self.K_CT


class Katz_H(Kernel):
    name, _default_scaler = "Katz", scaler.RhoWide

    def get_K(self, t):
        """
        H0 = (I - tA)^{-1}
        """
        size = self.A.shape[0]
        return np.linalg.inv(np.eye(size) - t * self.A)

    def _get_walk(self, t):
        rho = self.scaler.rho
        w.check_param(t * rho, 1 - 1e-9)
        return w.Walk(self._graph / rho, **w.geometric(t * rho))


class For_H(Kernel):
    name, _default_scaler = "For", scaler.FractionByDegreeWide

    def get_K(self, t):
        """
        H0 = (I + tL)^{-1}
        """
        size = self.A.shape[0]
        return np.linalg.inv(np.eye(size) + t * h.get_L(self.A))

    def _get_walk(self, t):
        w.check_param(t)
        leave = 1 / (1 + t * self._graph.sum(axis=1))
        return w.Walk(w.scale_rows(self._graph, t * leave), weight=lambda k: 1.0, left=leave)


class Abs_H(For_H):
    """
    Absorption kernel, a walk is absorbed in every node with rate t. It is For with 1/t instead of t
    """

    name, _default_scaler = "Abs", scaler.FractionByDegreeReciprocal

    def get_K(self, t):
        """
        H = (tI + L)^{-1}
        """
        return super().get_K(1 / t) / t

    def _get_walk(self, t):
        walk = super()._get_walk(1 / t)
        walk.left = walk.left / t
        return walk


class Comm_H(SpectralKernel):
    name, _default_scaler = "Comm", scaler.FractionByDegreeWide

    def get_K(self, t):
        """
        H0 = exp(tA)
        """
        return h.expm_shifted(t * self.A)

    @cached_property
    def _rho(self):
        return scaler.spectral_radius(self._graph)

    def _get_walk(self, t):
        w.check_param(t)
        return w.Walk(
            self._graph / self._rho, **{**w.exponential(t * self._rho), "rest": None}, log_factor=t * self._rho
        )


class Heat_H(SpectralKernel):
    name, _default_scaler = "Heat", scaler.FractionByDegreeWide

    @cached_property
    def L(self):
        return h.get_L(self.A)

    def _get_M(self):
        return -self.L

    def get_K(self, t):
        """
        H0 = exp(-tL)
        """
        R = self._get_small_R(t)
        if R is not None:
            return R / len(R)
        d_max = np.max(np.diagonal(self.L))
        return h.expm_shifted(t * (d_max * np.eye(len(self.L)) - self.L), t * d_max)

    def _get_walk(self, t):
        w.check_param(t)
        d = self._graph.sum(axis=1)
        M = csr_array((self._graph + diags_array(d.max() - d)) / d.max())
        return w.Walk(M, **w.exponential(t * d.max()))


class NHeat_H(Kernel):
    name, _default_scaler = "NHeat", scaler.FractionWide

    @cached_property
    def nL(self):
        return h.get_normalized_L(self.A)

    @cached_property
    def nA(self):
        d = np.sum(self.A, axis=0)
        return self.A / np.sqrt(np.outer(d, d))

    def get_K(self, t):
        """
        H0 = exp(-t*nL)
        """
        return h.expm_shifted(t * self.nA, t)

    def _get_walk(self, t):
        w.check_param(t)
        d = self._degrees
        return w.Walk(w.scale_rows(self._graph, 1 / d), **w.exponential(t), left=d**-0.5, right=d**0.5)


class SCT_H(CT_H):
    name, _default_scaler = "SCT", scaler.FractionWide

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.sigma = self.K_CT.std()
        self.Kds = self.K_CT / (self.sigma + self.EPS)

    def get_K(self, alpha):
        """
        H = 1/(1 + exp(-αL+/σ))
        """
        return 1.0 / (1.0 + np.exp(-alpha * self.Kds))


class CCT_H(Kernel):
    name, _default_scaler = "CCT", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.K_CCT = self.H_CCT(self.A)

    def H_CCT(self, A: np.ndarray):
        """
        H = I - E / n
        M = D^{-1/2}(A - dd^T/vol(G))D^{-1/2},
            d is a vector of the diagonal elements of D,
            vol(G) is the volume of the graph (sum of all elements of A)
        K_CCT = HD^{-1/2}M(I - M)^{-1}MD^{-1/2}H
        """
        size = A.shape[0]
        I = np.eye(size)
        d = np.sum(A, axis=0).reshape((-1, 1))
        D05 = np.diag(np.power(d, -0.5)[:, 0])
        H = np.eye(size) - np.ones((size, size)) / size
        volG = np.sum(A)
        M = D05.dot(A - d.dot(d.transpose()) / volG).dot(D05)
        return H.dot(D05).dot(M).dot(np.linalg.pinv(I - M)).dot(M).dot(D05).dot(H)

    def get_K(self, alpha=None):
        return self.K_CCT


class SCCT_H(CCT_H):
    name, _default_scaler = "SCCT", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.sigma = self.K_CCT.std()
        self.Kds = self.K_CCT / self.sigma

    def get_K(self, alpha):
        """
        H = 1/(1 + exp(-αL+/σ))
        """
        return 1.0 / (1.0 + np.exp(-alpha * self.Kds))


class PPR_H(Kernel):
    name, _default_scaler = "PPR", scaler.Linear

    @cached_property
    def I(self):
        return np.eye(self.A.shape[0])

    @cached_property
    def P(self):
        return h.get_P(self.A)

    def get_K(self, alpha):
        """
        H = (I - αP)^{-1}
        """
        return np.linalg.inv(self.I - alpha * self.P)

    def _get_walk(self, alpha):
        w.check_param(alpha, 1)
        d = self._degrees
        return w.Walk(w.scale_rows(self._graph, 1 / d), **w.geometric(alpha), left=1 / d, right=d)


class ModifPPR_H(Kernel):
    name, _default_scaler = "ModifPPR", scaler.LinearWide

    @cached_property
    def D(self):
        return h.get_D(self.A)

    def get_K(self, alpha):
        """
        H = (I - αP)^{-1}*D^{-1} = (D - αA)^{-1}
        """
        return np.linalg.inv(self.D - alpha * self.A)

    def _get_walk(self, alpha):
        w.check_param(alpha, 1)
        d = self._degrees
        return w.Walk(w.scale_rows(self._graph, 1 / d), **w.geometric(alpha), left=1 / d)


class HeatPR_H(Kernel):
    name, _default_scaler = "HeatPR", scaler.FractionWide

    @cached_property
    def I(self):
        return np.eye(self.A.shape[0])

    @cached_property
    def P(self):
        return h.get_P(self.A)

    def get_K(self, t):
        """
        H = expm(-t(I - P))
        """
        return h.expm_shifted(t * self.P, t)

    def _get_walk(self, t):
        w.check_param(t)
        d = self._degrees
        return w.Walk(w.scale_rows(self._graph, 1 / d), **w.exponential(t), left=1 / d, right=d)


class DF_H(SpectralKernel):
    name, _default_scaler = "DF", scaler.FractionByDegree

    def __init__(self, A: np.ndarray, n_iter=30):
        super().__init__(A)
        self.n_iter = n_iter
        self.dfac = self.calc_double_factorial(n_iter)

    @staticmethod
    def calc_double_factorial(max_k):
        mem = np.zeros((max_k + 1,))
        mem[0], mem[1] = 1, 1
        for i in range(2, max_k + 1):
            mem[i] = mem[i - 2] * i
        return mem

    def _get_ratio(self, t, values, leading):
        coef = 1 / self.dfac[: self.n_iter]
        return np.polynomial.polynomial.polyval(t * values, coef) / np.polynomial.polynomial.polyval(t * leading, coef)

    def get_K(self, t):
        tA = t * self.A
        K, tA_k = np.eye(tA.shape[0]), np.eye(tA.shape[0])
        for i in range(1, self.n_iter):
            tA_k = tA_k.dot(tA)
            K += tA_k / self.dfac[i]
        return K

    def _get_walk(self, t):
        w.check_param(t)
        return w.Walk(self._graph, weight=lambda k: float(t) ** k / self.dfac[k], last=self.n_iter - 1)
