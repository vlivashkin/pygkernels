import logging

import networkx as nx
import numpy as np
from joblib import Parallel, delayed
from sklearn.utils import check_random_state
from tqdm import tqdm

from pygkernels.data.utils import np2nx


class GraphGenerator:
    @classmethod
    def params_from_adj_matrix(cls, A, partition, name=None):
        return cls.params_from_graph(np2nx(A, partition), name=name)

    @classmethod
    def params_from_graph(cls, G, name=None) -> "GraphGenerator":
        raise NotImplementedError()

    def generate_graph(self, seed=None) -> (np.ndarray, np.ndarray):
        raise NotImplementedError()

    def generate_info(self, n_graphs) -> dict:
        raise NotImplementedError()

    def generate_connected_graph(self, seed=None):
        A, partition = self.generate_graph(seed)
        random_state = check_random_state(seed)
        G = nx.from_numpy_array(A)
        while not nx.is_connected(G):
            components = list(nx.connected_components(G))
            print(f"not connected! {len(components)} components")
            u, v = random_state.choice(list(components[0])), random_state.choice(list(components[1]))
            G.add_edge(u, v)
            A[u, v] = A[v, u] = 1
        return A, partition

    def generate_graphs(self, n_graphs, is_connected=True, verbose=False, n_jobs=1, seed=0):
        """
        :param seed: seed of the first graph, the next ones have seed + 1, seed + 2, ...
            Batches with the same seed are the same graphs.
        """
        logging.info(f"{self.__class__.__name__}: count={n_graphs}")

        graphs_range = range(seed, seed + n_graphs)
        if verbose:
            graphs_range = tqdm(graphs_range, desc=f"{self.__class__.__name__}")
        generate_method = self.generate_connected_graph if is_connected else self.generate_graph
        graphs = Parallel(n_jobs=n_jobs)(delayed(generate_method)(graph_seed) for graph_seed in graphs_range)
        info = self.generate_info(n_graphs)
        return graphs, info
