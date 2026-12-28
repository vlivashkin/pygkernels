import numpy as np
import torch

from pygkernels.cluster.base import torch_func


def _inertia(h, e, K, labels):
    """
    Sum over nodes of (h_c - e_i)^T K (h_c - e_i), where c is the cluster of node i
    """
    h_e = h[labels] - e
    return torch.einsum("ki,ij,kj->", [h_e, K, h_e])


def _modularity(A, labels):
    """
    Simplified version only for undirected graphs
    """
    A = A + torch.diag(torch.diagonal(A))  # a self-loop adds two to the degree of its node
    n_edges = torch.sum(A)
    degrees = torch.sum(A, dim=1, keepdim=True)

    Q_items = A - degrees.mm(degrees.transpose(1, 0)) / n_edges
    Q = torch.zeros((), dtype=Q_items.dtype, device=Q_items.device)
    for class_name in range(torch.max(labels).item() + 1):
        mask = labels == class_name
        Q += torch.sum(Q_items[mask][:, mask])
    return Q / n_edges


@torch_func
def kmeanspp(K, n_clusters, random_state, device):
    """
    k-means++ initialization for k-means
    The method will work only if all the distances is finite
    """
    assert ~torch.any(torch.isnan(K))

    n = K.shape[0]
    e = torch.eye(n, dtype=torch.float32).to(device)
    h = torch.zeros((n_clusters, n), dtype=torch.float32).to(device)

    first_centroid = random_state.randint(n)
    h[0, first_centroid] = 1
    for c_idx in range(1, n_clusters):
        h_e = h[:c_idx].unsqueeze(1) - e.unsqueeze(0)  # [c_idx, n, n]
        # h_e K h_e is already a squared distance; rounding can make it a bit less than zero
        min_distances, _ = torch.min(torch.einsum("kni,ij,knj->kn", [h_e, K, h_e]), dim=0)
        min_distances = min_distances.clamp_min(0).double()
        if torch.sum(min_distances) > 0:
            p = (min_distances / min_distances.sum()).cpu().numpy()
            next_centroid = random_state.choice(range(n), p=p)
        else:  # no way to make all different centroids; let's choose random one just for rerun
            next_centroid = random_state.choice(range(n))
        h[c_idx, next_centroid] = 1
    return h


@torch_func
def predict(K, h, max_iter: int, A, device):
    n_clusters, n = h.shape
    e = torch.eye(n, dtype=torch.float32).to(device)

    labels, success = torch.full((n,), -1, dtype=torch.int64).to(device), True
    for _ in range(max_iter):
        h_e = h.unsqueeze(1) - e.unsqueeze(0)  # [k, n, n]
        l = torch.einsum("kni,ij,knj->kn", [h_e, K, h_e]).argmin(dim=0)
        if torch.all(labels == l):  # early stop
            break
        labels = l

        U = torch.zeros((n, n_clusters), dtype=torch.float32).to(device)
        U[range(n), labels] = 1
        nn = U.sum(dim=0, keepdim=True)
        if torch.any(nn == 0):  # empty cluster! exit with success=False
            success = False
            break
        h = (U / nn).transpose(0, 1)

    inertia = _inertia(h, e, K, labels)
    modularity = _modularity(A, labels) if A is not None else None
    return labels, inertia, modularity, success


@torch_func
def iterative_predict(K, h, max_iter: int, eps: float, A, random_state, device):
    n_clusters, n = h.shape
    e = torch.eye(n, dtype=torch.float32).to(device)

    # initialization
    h_e = h.unsqueeze(1) - e.unsqueeze(0)  # [k, n, n]
    l = torch.einsum("kni,ij,knj->kn", [h_e, K, h_e]).argmin(dim=0)

    U = torch.zeros((n, n_clusters), dtype=torch.float32).to(device)
    U[range(n), l] = 1
    nn = U.sum(dim=0, keepdim=True)
    if torch.any(nn == 0):  # bad start, rerun
        inertia = _inertia(h, e, K, l)
        modularity = _modularity(A, l) if A is not None else None
        return l, inertia, modularity, False
    h = (U / nn).transpose(0, 1)
    nn = nn.squeeze(0)

    # iterative steps
    labels = l.clone()
    for _ in range(max_iter):
        node_order = np.array(list(range(n)))
        random_state.shuffle(node_order)
        for i in node_order:  # for each node
            own = l[i].item()
            if nn[own] == 1:  # the move would leave an empty cluster
                continue
            h_ei = h - e[i][None]
            distances = torch.einsum("ki,ij,kj->k", [h_ei, K, h_ei])
            ΔJ1 = nn / (nn + 1 + eps) * distances
            ΔJ1[own] = np.inf  # the node is there already
            ΔJ1, k_star = ΔJ1.min(dim=0)
            ΔJ2 = nn[own] / (nn[own] - 1 + eps) * distances[own]
            if ΔJ1 - ΔJ2 < 0:
                h[own] = 1.0 / (nn[own] - 1 + eps) * (nn[own] * h[own] - e[i])
                h[k_star] = 1.0 / (nn[k_star] + 1 + eps) * (nn[k_star] * h[k_star] + e[i])
                U[i, own], U[i, k_star] = 0, 1
                nn[own], nn[k_star] = nn[own] - 1, nn[k_star] + 1
                l[i] = k_star

        if torch.all(labels == l):  # early stop
            break
        labels = l.clone()

    inertia = _inertia(h, e, K, labels)
    modularity = _modularity(A, labels) if A is not None else None
    return labels, inertia, modularity, torch.isfinite(inertia).item()
