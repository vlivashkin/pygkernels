import unittest

import numpy as np

import pygkernels.measure.shortcuts as h
from pygkernels.data import Datasets, StochasticBlockModel
from pygkernels.measure import distances, kernels, Abs_H, CT_H, DF_H, FE_D, Katz_H, SCT_H, logAbs_H, logDF_H, logFor_D, logKatz_H


class TestCommuteTime(unittest.TestCase):
    def test_pseudoinverse(self):
        graphs = [StochasticBlockModel(n, 2, p_in=0.3, p_out=0.1).generate_connected_graph(n)[0] for n in range(20, 150)]
        for A in graphs + [Datasets().karate[0][0]]:
            K = CT_H(A).get_K()
            n = len(A)
            np.testing.assert_allclose(K.sum(axis=0), 0, atol=1e-8)
            np.testing.assert_allclose(h.get_L(A) @ K, np.eye(n) - 1 / n, atol=1e-8)

    def test_not_connected(self):
        A = np.kron(np.eye(2), np.ones((3, 3)) - np.eye(3))
        np.testing.assert_allclose(CT_H(A).get_K(), np.kron(np.eye(2), (np.eye(3) - 1 / 3) / 3), atol=1e-12)

    def test_sigmoid_commute_time(self):
        """If the zero eigenvalue is inverted, all values of the kernel are the same"""
        K = SCT_H(Datasets().karate[0][0]).get_K(1)
        self.assertGreater(K.std(), 0.1)


class TestSmallValues(unittest.TestCase):
    """The logarithm needs all elements to be positive, and for distant nodes they are tiny"""

    def setUp(self):
        self.path = np.diag(np.ones(31), 1) + np.diag(np.ones(31), -1)

    def test_katz(self):
        for param in (0.1, 0.5, 0.9):
            kernel = Katz_H(self.path)
            K = kernel.get_K(kernel.scaler.scale(param))
            self.assertGreater(K.min(), 0)
            self.assertTrue(np.all(np.isfinite(logKatz_H(self.path).get_K(kernel.scaler.scale(param)))))

    def test_abs(self):
        for t in (0.5, 0.9, 1 - 1e-9):
            K = Abs_H(self.path).get_K(t)
            np.testing.assert_allclose((np.diag(self.path.sum(axis=0)) - (1 - t) * self.path) @ K, np.eye(32), atol=1e-12)
            self.assertGreater(K.min(), 0)
            self.assertTrue(np.all(np.isfinite(logAbs_H(self.path).get_K(t))))

    def test_abs_limit(self):
        """There is no inverse at t = 0, the kernel becomes the pseudo-inverse of the Laplacian"""
        np.testing.assert_allclose(Abs_H(self.path).get_K(0), CT_H(self.path).get_K())


class TestDoubleFactorial(unittest.TestCase):
    @staticmethod
    def _by_definition(A, t, n_terms):
        """Sum of (tA)^k / k!! with terms computed from the previous ones, so that nothing overflows"""
        term, previous, K = t * A, np.eye(len(A)), np.eye(len(A)) + t * A
        for k in range(2, n_terms):
            term, previous = previous @ A @ A * (t * t / k), term
            K = K + term
        return K

    def test_whole_series(self):
        """The first 30 terms are enough only when t is small"""
        A, _ = StochasticBlockModel(30, 2, p_in=0.4, p_out=0.1).generate_connected_graph(seed=0)
        rho = np.linalg.eigvalsh(A)[-1]
        for x in (0.1, 1, 5, 20):
            K = DF_H(A).get_K(x / rho)
            np.testing.assert_allclose(K, self._by_definition(A, x / rho, 2000), rtol=1e-6)

    def test_distant_nodes(self):
        path = np.diag(np.ones(59), 1) + np.diag(np.ones(59), -1)
        for t in (0.1, 1, 3):
            np.testing.assert_allclose(DF_H(path).get_K(t), self._by_definition(path, t, 500), rtol=1e-9)
            self.assertTrue(np.all(np.isfinite(logDF_H(path).get_K(t))))

    def test_not_connected(self):
        A = np.kron(np.eye(2), np.ones((3, 3)) - np.eye(3))
        np.testing.assert_allclose(DF_H(A).get_K(1), self._by_definition(A, 1, 100))


class TestSideEffects(unittest.TestCase):
    def setUp(self):
        self.A = Datasets().karate[0][0].astype(np.float64)

    def test_numpy_errors(self):
        """FE_D switched on exceptions for a division by zero in the whole program"""
        before = np.geterr()
        FE_D(self.A).get_D(1.0)
        self.assertEqual(np.geterr(), before)

    def test_ewlog_keeps_its_argument(self):
        K = np.array([[1.0, 0.0], [-1.0, 2.0]])
        logK = h.ewlog(K)
        np.testing.assert_array_equal(K, [[1, 0], [-1, 2]])
        np.testing.assert_array_equal(logK, [[0, -np.inf], [-np.inf, np.log(2)]])

    def test_names_are_different(self):
        for measures in (distances, kernels):
            self.assertEqual(len(set(x.name for x in measures)), len(measures))

    def test_grid_search(self):
        params = np.linspace(0.1, 0.9, 5)
        distance = logFor_D(self.A)
        results = distance.grid_search(params)
        self.assertEqual(results.shape, (5, 34, 34))
        np.testing.assert_allclose(results[2], distance.get_D(distance.scaler.scale(0.5)))


class TestShortcuts(unittest.TestCase):
    """The same matrices by their definitions"""

    def setUp(self):
        self.A, _ = StochasticBlockModel(30, 2, p_in=0.4, p_out=0.1).generate_connected_graph(seed=0)
        self.D = np.diag(self.A.sum(axis=0))

    def test_normalized_matrices(self):
        D_inv = np.linalg.inv(self.D)
        np.testing.assert_allclose(h.get_P(self.A), D_inv @ self.A)
        np.testing.assert_allclose(
            h.get_normalized_L(self.A), np.sqrt(D_inv) @ (self.D - self.A) @ np.sqrt(D_inv), atol=1e-14
        )

    def test_centering(self):
        distances = np.random.RandomState(0).random_sample((30, 30))
        H = np.eye(30) - 1 / 30
        np.testing.assert_allclose(h.D_to_K(distances), -0.5 * H @ distances @ H, atol=1e-14)

    def test_spectral_radius(self):
        bipartite = np.kron(np.array([[0, 1], [1, 0]]), np.ones((3, 3)))
        directed = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]])
        for A in (self.A, bipartite, directed):
            expected = np.max(np.abs(np.linalg.eigvals(A)))
            self.assertAlmostEqual(h.get_spectral_radius(A), expected)


if __name__ == "__main__":
    unittest.main()
