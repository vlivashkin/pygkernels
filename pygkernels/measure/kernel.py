from abc import ABC
from functools import cached_property

import numpy as np
from scipy.linalg import expm

from pygkernels.measure import scaler
from . import shortcuts as h


class Kernel(ABC):
    EPS = 10**-10
    name, _default_scaler = None, None
    _parent_distance_class, _parent_kernel_class = None, None

    def __init__(self, A: np.ndarray, **parent_params):
        assert not (self._parent_distance_class and self._parent_kernel_class)
        assert not parent_params or self._parent_distance_class or self._parent_kernel_class
        if self._parent_distance_class:
            self._parent_kernel = None
            self._parent_distance = self._parent_distance_class(A, **parent_params)
            self._default_scaler = self._parent_distance._default_scaler
        elif self._parent_kernel_class:
            self._parent_kernel = self._parent_kernel_class(A, **parent_params)
            self._parent_distance = None
            self._default_scaler = self._parent_kernel._default_scaler
        self.scaler: scaler.Scaler = self._default_scaler(A)
        self.A = A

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
    name, _default_scaler = "Katz", scaler.Rho

    def get_K(self, t):
        """
        H0 = (I - tA)^{-1}
        """
        size = self.A.shape[0]
        return np.linalg.pinv(np.eye(size) - t * self.A)


class For_H(Kernel):
    name, _default_scaler = "For", scaler.Fraction

    def get_K(self, t):
        """
        H0 = (I + tL)^{-1}
        """
        size = self.A.shape[0]
        return np.linalg.inv(np.eye(size) + t * h.get_L(self.A))


class Comm_H(SpectralKernel):
    name, _default_scaler = "Comm", scaler.Fraction

    def get_K(self, t):
        """
        H0 = exp(tA)
        """
        return expm(t * self.A)  # if t < 30 else None


class Heat_H(SpectralKernel):
    name, _default_scaler = "Heat", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.L = h.get_L(self.A)

    def _get_M(self):
        return -self.L

    def get_K(self, t):
        """
        H0 = exp(-tL)
        """
        R = self._get_small_R(t)
        return expm(-t * self.L) if R is None else R / len(R)


class NHeat_H(Kernel):
    name, _default_scaler = "NHeat", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.nL = h.get_normalized_L(A)

    def get_K(self, t):
        """
        H0 = exp(-t*nL)
        """
        return expm(-t * self.nL)


class SCT_H(CT_H):
    name, _default_scaler = "SCT", scaler.Fraction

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
        self.K_CCT = self.H_CCT(A)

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

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.I = np.eye(A.shape[0])
        self.P = h.get_P(A)

    def get_K(self, alpha):
        """
        H = (I - αP)^{-1}
        """
        return np.linalg.inv(self.I - alpha * self.P)


class ModifPPR_H(Kernel):
    name, _default_scaler = "ModifPPR", scaler.Linear

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.D = h.get_D(A)

    def get_K(self, alpha):
        """
        H = (I - αP)^{-1}*D^{-1} = (D - αA)^{-1}
        """
        return np.linalg.inv(self.D - alpha * self.A)


class HeatPR_H(Kernel):
    name, _default_scaler = "HeatPR", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.I = np.eye(A.shape[0])
        self.P = h.get_P(A)

    def get_K(self, t):
        """
        H = expm(-t(I - P))
        """
        return expm(-t * (self.I - self.P))


class DF_H(SpectralKernel):
    name, _default_scaler = "DF", scaler.Fraction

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


class Abs_H(Kernel):
    name, _default_scaler = "Abs", scaler.Fraction

    def __init__(self, A: np.ndarray, rates=None):
        """
        :param rates: absorption rates of the nodes, positive. By default they are equal
        """
        super().__init__(A)
        self.L = h.get_L(A.astype(np.float64))
        self.rates = np.ones(len(A)) if rates is None else np.asarray(rates, dtype=np.float64)
        assert self.rates.shape == (len(A),) and np.all(self.rates > 0)

    def get_K(self, t):
        """
        H = (tR + L)^{-1}, R = Diag(rates)
        """
        if t == 0:
            return np.linalg.pinv(self.L, rtol=None)  # the limit of the distances
        return np.linalg.inv(t * np.diag(self.rates) + self.L)
