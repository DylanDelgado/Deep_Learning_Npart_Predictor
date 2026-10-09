import unittest
import numpy as np
from analysis.performance import cbwc_errors


class PerformanceTests(unittest.TestCase):
    def test_event_weighted_mae_and_rmse(self):
        # Unequal group sizes distinguish event weighting from an average of bin MAEs.
        error = np.array([-1., 3., 10.])
        result = cbwc_errors(error, [0, 0, 1], [np.ones(3, dtype=bool)])
        np.testing.assert_allclose(result[0], [14/3, np.sqrt(110/3), 4])

    def test_bootstrap_weights_equal_repeated_events(self):
        error = np.array([-2., 1., 4.])
        weights = np.array([2, 0, 3])
        result = cbwc_errors(error, [0, 1, 2], [np.ones(3, dtype=bool)], weights)
        repeated = np.repeat(error, weights)
        np.testing.assert_allclose(result[0], [abs(repeated).mean(),
                                              np.sqrt((repeated**2).mean()), repeated.mean()])

    def test_empty_bin(self):
        result = cbwc_errors([1], [0], [np.array([False])])
        self.assertTrue(np.isnan(result).all())
