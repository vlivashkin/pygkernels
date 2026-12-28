import numpy as np
from sklearn.utils import deprecated


@deprecated()
def normalize(dm):
    return dm / dm.std() if dm.std() != 0 else dm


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


def get_L_pinv(A):
    """
    Pseudo-inverse of the Laplacian matrix.
    The computed value of its zero eigenvalue is about 10^-15 of the biggest one, and the default threshold of
    np.linalg.pinv is the same. When rounding makes it a bit bigger, 10^15 is added to all elements of the result.
    """
    L = get_L(A)
    return np.linalg.pinv(L, rcond=10 * L.shape[0] * np.finfo(np.float64).eps, hermitian=True)


def get_P(A):
    """
    Markov matrix.
    P = D^{-1}*A
    """
    D = get_D(A)
    return np.linalg.inv(D).dot(A)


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
