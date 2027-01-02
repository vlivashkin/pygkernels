[![Build Status](https://app.travis-ci.com/vlivashkin/pygkernels.svg?branch=master)](https://app.travis-ci.com/vlivashkin/pygkernels)
[![tests](https://github.com/vlivashkin/pygkernels/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/vlivashkin/pygkernels/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/vlivashkin/pygkernels/branch/master/graph/badge.svg)](https://codecov.io/gh/vlivashkin/pygkernels)
# pygkernels &mdash; Kernels on Graphs for Python

Framework for clustering graph nodes using various similarity/dissimilarity measures.

#### List of measures:
* Adjacency matrix based kernels:
  * **Katz**: Katz kernel (a.k.a. Walk, Von Neumann diffusion kernel)
  * **Comm**: Communicability kernel (a.k.a. Exponential diffusion kernel)
  * **DFS**: Double Factorial similarity
* Laplacian based kernels:
  * **For**, **Abs**: Forest kernel (a.k.a. Regularized Laplacian kernel) and Absorption kernel, the same measure with 1/t instead of t
  * **Heat**: Heat kernel (a.k.a. Laplacian exponential diffusion kernel)
  * **NHeat**: Normalized Heat kernel
* Markov matrix based kernels and measures:
  * **PPR**: Personalized PageRank
  * **MPPR**: Modified Personalized PageRank
  * **HPR**: PageRank heat similarity measure
  * **RSP**: Randomized Shortest Path distance
  * **FE**: Free Energy distance
* Sigmoid Commute Time:
  * **SCT**: Sigmoid Commute Time
  * **CCT**: Corrected Commute Time
  * **SCCT**: Sigmoid Corrected Commute Time
* **SP-CT**: Shortest Path, Commute Time, and their linear combination
* logarithmic version of every measure

Every measure is presented as dissimilarity (distance) and similarity (kernel/proximity) measure. All of them can be used in any classification/clustering/community detection algorithm which uses kernel trick (e.g. kernel k-means).

#### The same measures under other names
Many of these measures were introduced several times. A name in the right column gives the same matrix up to a constant factor, or the same distances between nodes, unless something else is said. "Plus uᵢ + uⱼ" means that every node adds its own term to the distance: the clusters are close, but not equal.

A is the adjacency matrix, D the degrees, L = D − A, 𝓛 = D⁻¹ᐟ² L D⁻¹ᐟ², P = D⁻¹A.

| Measure | Other names |
| --- | --- |
| **Katz**: (I − tA)⁻¹ | [status index](https://doi.org/10.1007/BF02289026) (Katz 1953), [von Neumann kernel](https://papers.nips.cc/paper/2316-learning-semantic-similarity) (Kandola and others 2002; without the term I), [proximity of walks](https://arxiv.org/abs/1103.2059) (Chebotarev 2012) |
| **logKatz** | [walk distance](https://arxiv.org/abs/1103.2059) (Chebotarev 2012) |
| **Comm**: exp(tA) | [exponential diffusion kernel](https://mlanthology.org/icml/2002/kondor2002icml-diffusion/) (Kondor, Lafferty 2002), [communicability](https://arxiv.org/abs/0707.0756) (Estrada, Hatano 2008), [communicability distance](https://doi.org/10.1016/j.laa.2012.01.017) (Estrada 2012), [flow distance](https://hal.science/hal-05432175v1) with Q = −A (Estrada 2026) |
| **logComm** | [communicability angle](https://doi.org/10.1137/141000555) (Estrada, Hatano 2016), [communicability cosine distance](https://doi.org/10.1007/s40314-023-02571-9) (Estrada 2024): functions of the same number, cos θ = exp(−D²) |
| **DF**: Σ tᵏAᵏ / k!! | [double-factorial communicability](https://arxiv.org/abs/1607.06807) (Estrada, Silver 2017) |
| **For**: (I + tL)⁻¹ = **Abs**: (tI + L)⁻¹ with 1/t instead of t | [relative forest accessibility](https://arxiv.org/abs/math/0602070) (Chebotarev, Shamis 1997), [regularized Laplacian kernel](https://doi.org/10.1007/978-3-540-45167-9_12) (Smola, Kondor 2003; with 𝓛), [partially absorbing random walk](https://papers.nips.cc/paper/4833-learning-with-partially-absorbing-random-walks) with equal rates (Wu and others 2012), [Matérn kernel](https://arxiv.org/abs/2010.15538) with ν = 1 (Borovitskiy and others 2021), [fundamental matrix of a graph with absorption](https://arxiv.org/abs/1611.02233) (Jacobsen, Tien 2018) and [absorption kernel](https://arxiv.org/abs/1802.06284) (Avrachenkov and others 2019) with equal rates |
| **logFor** = **logAbs** with 1/t instead of t | [logarithmic forest distance](https://arxiv.org/abs/0810.2717) (Chebotarev 2011) |
| **Heat**: exp(−tL) | [diffusion kernel](https://mlanthology.org/icml/2002/kondor2002icml-diffusion/) (Kondor, Lafferty 2002), [Markov exponential diffusion kernel](https://pmc.ncbi.nlm.nih.gov/articles/PMC9461149/) (as used by Taheri-Ledari and others 2022), [flow distance](https://hal.science/hal-05432175v1) with Q = L (Estrada 2026) |
| **logHeat** | [CIPE](https://arxiv.org/abs/2606.25293) (Zhang and others 2026): the cosine of its vectors is exp(−D). [Communication distance](https://arxiv.org/abs/2301.04514) of the Laplacian renormalization group (Villegas and others 2023): 1/K, the same order as −log K |
| **NHeat**: exp(−t𝓛) | [diffusion process](https://doi.org/10.1007/978-3-540-45167-9_12) (Smola, Kondor 2003) |
| **HeatPR**: exp(−t(I − P)) | [heat kernel PageRank](https://doi.org/10.1073/pnas.0708838104) (Chung 2007) |
| **logNHeat**, the logarithm of HeatPR has the same distances (**logHeatPR** in our papers) | [Poisson surprisal distance](https://doi.org/10.26034/la.cdclsl.2025.8344) (Courtain, Saerens 2025): plus uᵢ + uⱼ |
| **PPR**: (I − αP)⁻¹ | [personalized PageRank](https://doi.org/10.1016/S0169-7552%2898%2900110-X) (Brin, Page 1998), [random walk with restart](https://doi.org/10.1109/ICDM.2006.70) (Tong and others 2006), [partially absorbing random walk](https://papers.nips.cc/paper/4833-learning-with-partially-absorbing-random-walks) with rates proportional to the degrees (Wu and others 2012) |
| **ModifPPR**: (D − αA)⁻¹ | [regularized commute-time kernel](https://doi.org/10.1016/j.neunet.2012.03.001) (Fouss and others 2012), absorption kernel with rates proportional to the degrees |
| **logPPR**, the logarithm of ModifPPR has the same distances (**logModifPPR** in our papers). On graphs without weights = **FE** with α = exp(−β) | [free energy distance](https://arxiv.org/abs/1212.1666) (Kivimäki and others 2014), [potential distance](https://arxiv.org/abs/1302.6766) of the bag of paths (Françoisse and others 2017), logarithm of the [Laplace transformed hitting time](https://arxiv.org/abs/1511.00573) (Hashimoto and others 2015; not symmetric), [log-norm distance](https://proceedings.mlr.press/v162/sanmarti-n22a.html) with r = 1 (Fita Sanmartín and others 2022), [PMIK](https://doi.org/10.3390/e25121617) with α = 1/e (Chen and others 2023), [log-PageRank embedding](https://arxiv.org/abs/2207.11321) (Shur and others 2023): the leading singular vectors. Plus uᵢ + uⱼ: [surprisal distance](https://arxiv.org/abs/1302.6766) of the bag of paths, [PDist](https://arxiv.org/abs/2112.14944) (Zhang and others 2023). [DeepWalk as a matrix](https://arxiv.org/abs/1710.02971) (Qiu and others 2018) has equal weights of the first T steps instead of αᵏ |
| **CT**: L⁺ | [resistance distance](https://doi.org/10.1007/BF01164627) (Klein, Randić 1993), [commute-time kernel](https://doi.org/10.1109/TKDE.2007.46) (Fouss and others 2007), [diffusion distance](https://doi.org/10.3390/math13152380) (Estrada 2025) |
| **SCT** | [sigmoid commute-time kernel](https://doi.org/10.1016/j.datak.2008.10.006) (Yen and others 2009) |
| **CCT** | [amplified commute kernel](https://papers.neurips.cc/paper_files/paper/2010/hash/0d0871f0806eae32d30983b62252da50-Abstract.html) (von Luxburg and others 2010) |
| **RSP** | [randomized shortest-path dissimilarity](https://doi.org/10.1145/1401890.1401984) (Yen and others 2008) |

All measures are in the lists `kernels` and `distances`, each of them once. Abs and logAbs are not there, they are For and logFor with another parameter. FE is there, because on graphs with weights it is not logPPR. The matrix of any logarithm is `ModifPPR_H(A).get_logK(t)`. In our paper of 2021 Abs and logAbs were other measures: ModifPPR and logModifPPR with α = 1 − t.

#### Parameters
Every measure has a `scaler`, it turns a point x from 0 to 1 into the parameter of the measure: `kernel.scaler.scale(x)`. The transformations are chosen on LFR graphs, so that 16 points with an even step are enough to come close to the best parameter.

| Measures | Parameter at the point x |
| --- | --- |
| RSP, FE | β = (1 − x) / x |
| logPPR | α = e<sup>−β</sup> with the same β, so without weights logPPR is FE at every point |
| logKatz | t = e<sup>−β</sup> / ρ, where ρ is the largest eigenvalue of A |
| logNHeat | t = 1 / (e<sup>β</sup> − 1) |
| logFor, logComm, logHeat, logDF | t = 1 / (e<sup>β</sup> − 1) / d, where d is the mean degree |
| For, Comm, Heat | t = 2x / (1 − x) / d |
| DF | t = x / (1 − x) / d |
| NHeat, HeatPR, SCT | t = 8x / (1 − x) |
| SCCT | t = 0.5x / (1 − x) |
| Katz | t = 8x / (1 + 7x) / ρ |
| PPR | α = x |
| ModifPPR | α = 8x / (1 + 7x) |
| Abs, logAbs | 1 / t of For and logFor at the same point |
| SP-CT | x, from CT at 0 to SP at 1 |

#### List of clustering algoritms:
* Kernel k-means (GPU support, powered with pytorch)
* Spectral clustering
* Ward clustering
* Wrappers for kernel k-means from kernlab, sklearn k-means

#### Graph generators:
* Stochastic Block Model
* LFR (networkx wrapper)

#### Graph datsets:
https://github.com/vlivashkin/community-graphs

## Install
```bash
pip install git+https://github.com/vlivashkin/pygkernels.git
```


## Usage

#### Simple clustering:
```python
import networkx as nx
from pygkernels.cluster import KKMeans
from pygkernels.measure import logComm_H

G = nx.read_gml('news_2cl1.gml')
A = nx.adjacency_matrix(G).toarray()

estimator = KKMeans(n_clusters=2)
K = logComm_H(A).get_K(param=0.1)
partition = estimator.predict(K, A=A)
```
k-means runs several times and keeps the partition with the highest modularity. If edges between the clusters may be denser than inside them, use `KKMeans(n_clusters=2, init_measure="likelihood")`.

#### Graphs of networkx:
Every measure takes an undirected networkx graph as well as a matrix. `kernel.nodes` has the names of the nodes in the order of rows and columns, and `get_rows` takes names.
```python
kernel = logComm_H(G)
partition = KKMeans(n_clusters=2).predict(kernel.get_K(param=0.1), A=kernel.A)
clusters = dict(zip(kernel.nodes, partition))

row = kernel.get_rows(0.1, nodes=["ann"])[0]
similarity = dict(zip(kernel.nodes, row))
```
The attribute `weight` of an edge is its strength: a larger weight brings nodes closer, and an edge without it has weight 1.

#### Large graphs, rows for a few nodes:
The matrix of all pairs does not fit in memory for more than some ten thousand nodes. `get_rows` gives the rows of it for chosen nodes, the same numbers as `get_K(param)[nodes]`, from a sparse matrix.
```python
import scipy.sparse
from pygkernels.measure import logPPR_H

A = scipy.sparse.load_npz('graph.npz')
K = logPPR_H(A).get_rows(0.85, nodes=[5, 17, 99])  # 3 rows, one column for each node of the graph
nodes, values = logPPR_H(A).nearest(0.85, nodes=[5, 17, 99], k=20)  # 20 other nodes with the largest values in each row
```
`nearest` keeps only what it returns, so it can be asked about many nodes. A node that no path reaches has the value 0, or -inf in a logarithm.

It works without the full matrix for Katz, Comm, DF, For, Abs, Heat, NHeat, PPR, ModifPPR, HeatPR and their logarithms, on undirected graphs. `rtol` is the relative error of every entry, also of the smallest: 1e-8 by default. `n_jobs` is the number of threads, the numbers do not depend on it. The number of steps grows when PPR has α near 1 and when Heat meets a node with many edges. For Comm, Heat and DF with a large parameter `get_K` of some measures leaves out a part which does not change the distances; `get_rows` keeps it.

#### Extra data about the nodes:
Kernels of the same nodes can be added: the kernel of a graph and a kernel of attributes, coordinates, order, or another graph. `combine_kernels` brings them to the same scale first, so that `weights` can be compared.
```python
from pygkernels.measure import combine_kernels, logPPR_H

K_graph = logPPR_H(A).get_K(0.9)
K_attributes = X @ X.T  # X is a matrix of attributes, one row for each node
K = combine_kernels([K_graph, K_attributes], weights=[1, 0.2])
partition = KKMeans(n_clusters=2).predict(K, A=A)
```

#### Costs of edges in RSP and FE:
Both measures use two properties of an edge: how often a walk takes it, and what the step costs. By default the first is proportional to the weight and the second is 1 / weight. The costs can also be given as a separate matrix.
```python
from pygkernels.measure import FE_K

K = FE_K(A, C=costs).get_K(param=0.1)
```

#### Unknown parameter:
`choose_param` tries eight points of the scale of a measure and keeps the partition with the highest likelihood. The points are the same for every measure and graph. It returns the parameter too, so the kernel can be taken again with `get_K`.
```python
from pygkernels.measure import logComm_H
from pygkernels.scenario import choose_param

kernel = logComm_H(A)
partition, param = choose_param(KKMeans(n_clusters=2, init_measure="likelihood"), kernel)
K = kernel.get_K(param)
```
On LFR graphs, protein structures and real networks this is as good as 16 points within 0.01 ARI, on average over the measures. Katz, Comm and DF need all of them: `params_flat=np.linspace(0, 1, 16)`. SCCT needs no search, `SCCT_H(A).get_K(2)` is nearly as good for any graph.

#### Grid search measure parameters:
```python
import numpy as np
from sklearn.metrics import adjusted_rand_score
from pygkernels.cluster import KKMeans
from pygkernels.data import StochasticBlockModel
from pygkernels.measure import logComm_H
from pygkernels.scenario import ParallelByGraphs

n_graphs, n, k, p_in, p_out = 100, 100, 2, 0.3, 0.1  # params for SBM graph generator
n_params = 30  # grid search through n_params in [0, 1] space

graphs, _ = StochasticBlockModel(n, k, p_in=p_in, p_out=p_out).generate_graphs(n_graphs)
gridsearch = ParallelByGraphs(adjusted_rand_score, n_params, progressbar=True, ignore_errors=True)

params, ari, error = gridsearch.perform(KKMeans, logComm_H, graphs, k, n_jobs=4, n_gpu=0)  # n_gpu: how many GPUs to use
best_param = params[np.argmax(ari)]
```

#### Generate LFR graphs like datasets:
```python
from pygkernels.data import Datasets, LFRGenerator

(A, partition), info = Datasets()['news_2cl1_0.1']
gen = LFRGenerator.params_from_adj_matrix(A, partition, info['k'])
print(gen.generate_info())
A, partition = gen.generate_graph()
gen = LFRGenerator.params_from_adj_matrix(A, partition, info['k'])
print(gen.generate_info())
```

All examples are located in [./examples](./examples).
More usage approaches are in a separate repo https://github.com/vlivashkin/pygkernels-experiments

## Citation

```
@inproceedings{ivashkin2021dissecting,
  title={Dissecting graph measure performance for node clustering in LFR parameter space},
  author={Ivashkin, Vladimir and Chebotarev, Pavel},
  booktitle={International Conference on Complex Networks and Their Applications},
  pages={328--341},
  year={2021},
  organization={Springer}
}
```
