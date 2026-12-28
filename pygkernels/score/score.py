import itertools

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import rand_score
from sklearn.metrics.cluster import contingency_matrix


def max_accuracy(y_true, y_pred):
    """
    Fraction of nodes which are classified correctly in the best one-to-one matching of classes and clusters
    """
    M = contingency_matrix(y_true, y_pred)
    classes, clusters = linear_sum_assignment(M, maximize=True)
    return M[classes, clusters].sum() / len(y_true)


def rand_index(y_true, y_pred):
    return rand_score(y_true, y_pred)


def triplet_measure(y_true, D_pred):
    """
    Triplets of nodes i, j of the same class and a of another one: how often d(i, j) < d(i, a)
    """
    y_true, D_pred = np.asarray(y_true), np.asarray(D_pred)
    good, all = 0, 0
    for i in range(len(y_true)):
        same_class = y_true == y_true[i]
        to_others = np.sort(D_pred[i, ~same_class])
        same_class[i] = False
        to_same = D_pred[i, same_class]
        good += np.sum(len(to_others) - np.searchsorted(to_others, to_same, side="right"))
        all += len(to_same) * len(to_others)
    return good / all


def ranking(measure1_ari, measure2_ari):
    assert measure1_ari.shape == measure2_ari.shape
    # Spearman's coefficient is Pearson's one for ranks; the formula with squared differences is wrong if there are ties
    return np.corrcoef(stats.rankdata(measure1_ari), stats.rankdata(measure2_ari))[0, 1]


def copeland(results):
    scores = {name: 0 for name, _ in results}
    for a, b in list(itertools.combinations(results, 2)):

        if a[1] > b[1]:
            scores[a[0]] += 1
            scores[b[0]] -= 1
        elif a[1] < b[1]:
            scores[a[0]] -= 1
            scores[b[0]] += 1
    return scores


def FC(comms1, comms2):
    """
    Fraction of nodes which are classified incorrectly
    """
    return 1 - max_accuracy(comms1, comms2)


def modularity(A: np.array, partition):
    """
    Simplified version only for undirected graphs
    """
    A = A + np.diag(np.diagonal(A))  # a self-loop adds two to the degree of its node
    n_edges = np.sum(A)
    degrees = np.sum(A, axis=1, keepdims=True)

    Q_items = A - degrees.dot(degrees.T) / n_edges
    Q = 0
    for class_name in set(partition):
        mask = np.array(partition) == class_name
        Q += np.sum(Q_items[mask][:, mask])
    return Q / n_edges


def _create_krondecker(partition):
    n = len(partition)
    kron_mask = np.tile(partition, n) == np.repeat(partition, n)

    return np.reshape(kron_mask, (n, n))


def modularity2(AIJ, partition):
    # reverse = {}
    # for comm_idx, comm in enumerate(partition):
    #     for item in comm.tolist():
    #         reverse[item] = comm_idx + 1
    # partition = [reverse[x] for x in range(len(reverse))]

    AIJ = AIJ + np.diag(np.diagonal(AIJ))  # a self-loop adds two to the degree of its node
    n = len(AIJ)
    m = np.sum(AIJ)  # no of edges

    k = np.sum(AIJ, axis=1)
    expectation = np.reshape(np.tile(k, n) * np.repeat(k, n), (n, n)) / m
    kron = _create_krondecker(partition)

    # Q = (1 / 2m) * SUM(AIJ - (ki.kj / 2m)) ∂(ci, cj)
    return (1.0 / m) * np.sum(kron * (AIJ - expectation))
