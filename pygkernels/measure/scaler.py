from abc import ABC

import numpy as np


class Scaler(ABC):
    def __init__(self, A: np.ndarray = None):
        self.eps = 10**-10
        self.A = A

    def scale_list(self, ts):
        for t in ts:
            yield self.scale(t)

    def scale(self, t):
        return t

    def small(self, t):
        """
        For logarithms of kernels: exp(-β), where β is the parameter of FE at the same point. For t -> 0 the logarithm
        of a kernel gives the shortest path distance, and the best t is often less than the first step of an even grid
        """
        return np.exp(-(1.0 - t) / (t + self.eps))


class Linear(Scaler):  # no transformation, for SP-CT, PPR
    pass


class LinearWide(Scaler):  # ModifPPR: more points near 1
    def scale(self, t):
        return 8.0 * t / (1.0 + 7.0 * t)


class LinearLog(Scaler):  # logPPR
    def scale(self, t):
        return self.small(t)


class AlphaToT(Scaler):  # α > 0 -> 0 < t < α^{-1}
    def __init__(self, A: np.ndarray = None):
        super().__init__(A)
        cfm = np.linalg.eigvals(self.A)
        self.rho = np.max(np.abs(cfm))

    def scale(self, alpha):
        return 1 / ((1 / alpha + self.rho + self.eps) + self.eps)


class Rho(Scaler):
    def __init__(self, A: np.ndarray = None):
        super().__init__(A)
        cfm = np.linalg.eigvals(self.A)
        self.rho = np.max(np.abs(cfm))

    def scale(self, t):
        return t / (self.rho + self.eps)


class RhoWide(Rho):  # pWalk: more points near 1 / rho
    def scale(self, t):
        return super().scale(8.0 * t / (1.0 + 7.0 * t))


class RhoLog(Rho):  # Walk
    def scale(self, t):
        return super().scale(self.small(t))


class Fraction(Scaler):  # SCCT
    def scale(self, t):
        return 0.5 * t / (1.0 - t + self.eps)


class FractionWide(Scaler):  # NHeat, HeatPR, SCT: the best t is often above 10
    def scale(self, t):
        return 8.0 * t / (1.0 - t + self.eps)


class FractionLog(Scaler):  # logNHeat
    def scale(self, t):
        t = self.small(t)
        return t / (1.0 - t + self.eps)


class FractionByDegree(Scaler):  # DF, for bigger t it has large negative eigenvalues
    """
    These kernels are functions of tA or tL, and A and L grow with the degree. The middle of the grid is t = 1 / degree
    """

    def __init__(self, A: np.ndarray = None):
        super().__init__(A)
        self.mean_degree = np.sum(A) / len(A)

    def scale(self, t):
        return t / (1.0 - t + self.eps) / self.mean_degree


class FractionByDegreeWide(FractionByDegree):  # Forest, Comm, Heat
    def scale(self, t):
        return 2.0 * super().scale(t)


class FractionByDegreeLog(FractionByDegree):  # logForest, logComm, logHeat, logDF
    def scale(self, t):
        return super().scale(self.small(t))


class FractionByDegreeReciprocal(FractionByDegreeWide):  # Abs: 1 / t of Forest at the same point
    def scale(self, t):
        return 1.0 / max(super().scale(t), 1e-300)


class FractionByDegreeLogReciprocal(FractionByDegreeLog):  # logAbs: 1 / t of logForest at the same point
    def scale(self, t):
        return 1.0 / max(super().scale(t), 1e-300)


class FractionReversed(Scaler):  # RSP, FE
    def scale(self, beta):
        return (1.0 - beta) / (beta + self.eps)
