import unittest
import numpy as np
from analysis.cumulants import (cumulants, cbwc, compare_estimators,
                                compare_estimators_common_classes)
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

    def test_tied_scores_are_reproducible_and_populations_exact(self):
        selection = select_centrality([2, 2, 1, 1], [0, 50, 100])
        repeated = select_centrality([2, 2, 1, 1], [0, 50, 100])
        np.testing.assert_array_equal(selection.masks[0], repeated.masks[0])
        self.assertEqual(selection.counts.tolist(), [2, 2])

    def test_cut_values_follow_rank_boundaries_with_ties(self):
        score = np.array([5, 5, 5, 2, 2, 1])
        selection = select_centrality(score, [0, 50, 100])
        np.testing.assert_array_equal(selection.cut_values, [5, 2, 1])
        np.testing.assert_array_equal(selection.masks[0], [True, True, True, False, False, False])

    def test_rank_boundary_uses_percentile_rank_not_quantile_interpolation(self):
        selection = select_centrality([3, 2, 1], [0, 30, 100])
        self.assertEqual(selection.cut_values[1], 2)
        self.assertEqual(selection.counts[0], 1)

    def test_common_classes_reuse_same_event_membership(self):
        observable = np.array([0, 1, 2, 10, 11, 12])
        refmult = np.array([5, 4, 3, 2, 1, 0])
        prediction = np.array([0, 0, 1, 1, 2, 2])
        result = compare_estimators_common_classes(
            observable, {'ref': refmult, 'model': prediction}, refmult,
            [0, 50, 100], fine_width=1)
        direct = cbwc(observable, prediction, select_centrality(refmult, [0, 50, 100]).masks)
        np.testing.assert_allclose(result['model'], direct)

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            cbwc([1], [1], [[True]], fine_width=0)


if __name__ == '__main__':
    unittest.main()
