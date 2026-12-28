import numpy as np
from sklearn.utils import check_random_state

from pygkernels.data.graph_generator import GraphGenerator


class StochasticBlockModel(GraphGenerator):
    def __init__(
        self, n_nodes, n_classes, cluster_sizes=None, balance=None, p_in=None, p_out=None, probability_matrix=None
    ):
        self.n = n_nodes
        self.k = n_classes

        assert (p_in is None) ^ (probability_matrix is None), "provide either (p_in, p_out) or probability_matrix"
        if p_in is not None and p_out is not None:
            self.p_in = p_in
            self.p_out = p_out
            self.probability_matrix_mode = False
            probability_matrix_str = f"p_in={self.p_in}, p_out={self.p_out}"
        else:  # probability_matrix is not None
            assert probability_matrix.shape[0] == n_classes and probability_matrix.shape[1] == n_classes
            self.probability_matrix = probability_matrix
            self.probability_matrix_mode = True
            probability_matrix_str = "probability matrix"

        assert not (cluster_sizes is not None and balance is not None), "can't fill both cluster_sizes and balance"
        if balance is not None:
            softmax = lambda x, beta: np.exp(beta * x) / np.sum(np.exp(beta * x), axis=0)
            self.cluster_sizes = (
                [1] * self.k + (self.n - self.k) * softmax(np.arange(self.k)[::-1], beta=balance)
            ).astype(int)
            cluster_sizes_str = f"balance={balance:.2f}"
        elif cluster_sizes is not None:
            assert len(cluster_sizes) == n_classes
            self.cluster_sizes = list(cluster_sizes)
            cluster_sizes_str = f"cluster_sizes={cluster_sizes}"
        else:
            self.cluster_sizes = [self.n // self.k] * self.k
            cluster_sizes_str = f"equal classes"
        self.cluster_sizes[0] += self.n - np.sum(self.cluster_sizes)
        if np.min(self.cluster_sizes) < 1:
            raise ValueError(f"{self.n} nodes are not enough for {cluster_sizes_str}")

        name_parts = ["n={}".format(self.n), "k={}".format(self.k), cluster_sizes_str, probability_matrix_str]
        self.name = ", ".join(name_parts)

    def generate_info(self, n_graphs):
        info = {
            "name": "count:{}, {}".format(n_graphs, self.name),
            "n_graphs": n_graphs,
            "n": self.n,
            "k": self.k,
            "cluster_sizes": self.cluster_sizes,
            "probability_matrix_mode": self.probability_matrix_mode,
        }
        if not self.probability_matrix_mode:
            info.update({"p_in": self.p_in, "p_out": self.p_out})
        return info

    def generate_graph(self, seed=None):
        random_state = check_random_state(seed)

        partition = np.repeat(np.arange(self.k), self.cluster_sizes)

        i, j = np.triu_indices(self.n, k=1)
        if self.probability_matrix_mode:
            p = np.asarray(self.probability_matrix)[partition[i], partition[j]]
        else:
            p = np.where(partition[i] == partition[j], self.p_in, self.p_out)
        if np.any((p < 0) | (p > 1)):
            raise ValueError("probabilities have to be between 0 and 1")

        A = np.zeros((self.n, self.n))
        A[i, j] = random_state.random_sample(len(p)) >= 1 - p
        A += A.T

        return A, partition.tolist()
