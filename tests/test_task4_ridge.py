import unittest
import numpy as np
from scipy.optimize import nnls
from src.solution.task4_ridge import solve_ridge


class RidgeTest(unittest.TestCase):
    def test_matches_reference_nnls_with_active_nonnegative_bound(self):
        operator = np.array([[1., 0., 1.], [0., 1., 1.]])
        counts = np.array([0., 12.])
        prior = np.array([2., 1., 6.])
        expected, _ = nnls(np.vstack([operator, np.sqrt(.05)*np.eye(3)]),
                           np.r_[counts, np.sqrt(.05)*prior])
        actual, info = solve_ridge(operator, counts, prior)
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        self.assertLess(info['relative_kkt'], 1e-5)

    def test_rejects_nonfinite_prior(self):
        with self.assertRaises(ValueError):
            solve_ridge(np.eye(2), [1, 2], [np.nan, 1])
