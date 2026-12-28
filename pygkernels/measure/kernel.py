from abc import ABC

import numpy as np
from scipy.linalg import expm
from scipy.special import erf

from pygkernels.measure import scaler
from . import shortcuts as h


class Kernel(ABC):
    EPS = 10**-10
    name, _default_scaler = None, None
    _parent_distance_class, _parent_kernel_class = None, None

    def __init__(self, A: np.ndarray):
        assert not (self._parent_distance_class and self._parent_kernel_class)
        if self._parent_distance_class:
            self._parent_kernel = None
            self._parent_distance = self._parent_distance_class(A)
            self._default_scaler = self._parent_distance._default_scaler
        elif self._parent_kernel_class:
            self._parent_kernel = self._parent_kernel_class(A)
            self._parent_distance = None
            self._default_scaler = self._parent_kernel._default_scaler
        self.scaler: scaler.Scaler = self._default_scaler(A)
        self.A = A

    def get_K(self, param):
        if self._parent_distance:  # use D -> K transform
            D = self._parent_distance.get_D(param)
            return h.D_to_K(D)
        elif self._parent_kernel:  # use element-wise log transform
            H0 = self._parent_kernel.get_K(param)
            return h.ewlog(H0)
        else:
            raise NotImplementedError()


class CT_H(Kernel):
    name, _default_scaler = "CT", scaler.Linear

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.K_CT = h.get_L_pinv(self.A)

    def get_K(self, param=None):
        return self.K_CT


class Katz_H(Kernel):
    name, _default_scaler = "Katz", scaler.Rho

    def get_K(self, t):
        """
        H0 = (I - tA)^{-1}
        """
        size = self.A.shape[0]
        return np.linalg.inv(np.eye(size) - t * self.A)


class For_H(Kernel):
    name, _default_scaler = "For", scaler.Fraction

    def get_K(self, t):
        """
        H0 = (I + tL)^{-1}
        """
        size = self.A.shape[0]
        return np.linalg.inv(np.eye(size) + t * h.get_L(self.A))


class Comm_H(Kernel):
    name, _default_scaler = "Comm", scaler.Fraction

    def get_K(self, t):
        """
        H0 = exp(tA)
        """
        return expm(t * self.A)  # if t < 30 else None


class Heat_H(Kernel):
    name, _default_scaler = "Heat", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.L = h.get_L(self.A)

    def get_K(self, t):
        """
        H0 = exp(-tL)
        """
        return expm(-t * self.L)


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


class DF_H(Kernel):
    name, _default_scaler = "DF", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.eigenvalues, self.eigenvectors = np.linalg.eigh(self.A)

    def get_K(self, t):
        """
        H0 = I + tA + (tA)^2 / 2!! + (tA)^3 / 3!! + ... = f(tA), f(x) = exp(x^2 / 2) * (1 + sqrt(pi / 2) * erf(x / sqrt(2)))
        """
        x = t * self.eigenvalues
        with np.errstate(over="ignore", invalid="ignore"):
            f = np.exp(x**2 / 2) * (1 + np.sqrt(np.pi / 2) * erf(x / np.sqrt(2)))
            K = (self.eigenvectors * f).dot(self.eigenvectors.T)
        # all elements have an error of the size of the biggest one, so tiny elements need the series
        return self._sum_series(t) if np.min(K) < 1e-9 * np.max(K) else K

    def _sum_series(self, t):
        n, x2 = self.A.shape[0], (t * np.max(np.abs(self.eigenvalues))) ** 2
        t2A2 = t * t * self.A.dot(self.A)
        previous, term = np.eye(n), t * self.A
        K = previous + term
        k, n_reached, is_new_reached = 1, n, True
        # terms decrease when k > x^2; K[i, j] is zero until k is the length of the shortest path from i to j
        while k < 2 * x2 or np.any(term > np.finfo(np.float64).eps * K) or is_new_reached:
            k += 1
            previous, term = term, previous.dot(t2A2) / k
            K += term
            n_reached, is_new_reached = np.count_nonzero(K), np.count_nonzero(K) > n_reached
        return K


class Abs_H(Kernel):
    name, _default_scaler = "Abs", scaler.Fraction

    def __init__(self, A: np.ndarray):
        super().__init__(A)
        self.L = h.get_L(A)

    def get_K(self, t):
        """
        H0 = (tA + L)^{-1}
        """
        if t == 0:
            return h.get_L_pinv(self.A)
        return np.linalg.inv(t * self.A + self.L)
