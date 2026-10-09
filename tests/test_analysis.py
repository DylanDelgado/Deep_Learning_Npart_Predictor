import unittest
import numpy as np
from analysis.cumulants import cumulants, cbwc, compare_estimators
from analysis.centrality import select_centrality
from analysis.data import split_events


class AnalysisTests(unittest.TestCase):
    def test_known_cumulants(self):
        np.testing.assert_allclose(cumulants([0, 0, 2, 2]), [1, 1, 0, -2])

    def test_cbwc_removes_between_bin_variance(self):
        obs = np.array([0, 2, 10, 12])
        score = np.array([0, 0, 1, 1])
        result = cbwc(obs, score, [np.ones(4, dtype=bool)])
        np.testing.assert_allclose(result[0], [6, 1, 0, -2])
        self.assertEqual(cumulants(obs)[1], 26)

    def test_empty_class(self):
        result = compare_estimators([1, 2], {'ref': [1, 2]}, [0, 1, 100])
        self.assertTrue(np.isnan(result['ref'][0]).all())

    def test_shared_split(self):
        train, test = split_events(100)
        self.assertEqual(len(np.intersect1d(train, test)), 0)
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(100))
        np.testing.assert_array_equal(test, split_events(100)[1])

    def test_stable_ties(self):
        selection = select_centrality([2, 2, 1, 1], [0, 50, 100])
        np.testing.assert_array_equal(selection.masks[0], [True, True, False, False])

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            cbwc([1], [1], [[True]], fine_width=0)


if __name__ == '__main__':
    unittest.main()
