import unittest
import numpy as np
from analysis.cumulants import (cumulants, cbwc, compare_estimators,
                                compare_estimators_common_classes, prepare_groups,
                                grouped_cbwc, quantities, plot_cumulants)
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

    def test_grouped_cbwc_matches_direct_and_weighted_resample(self):
        observable = np.array([0, 1, 2, 10, 11, 12], dtype=float)
        score = np.array([0, 0, 1, 1, 2, 2], dtype=float)
        masks = [np.array([1, 1, 1, 0, 0, 0], dtype=bool),
                 np.array([0, 0, 0, 1, 1, 1], dtype=bool)]
        groups = prepare_groups(observable, score, masks)
        weights = np.array([1, 2, 1, 0, 1, 2])
        expanded = np.repeat(np.arange(len(observable)), weights)
        direct = cbwc(observable[expanded], score[expanded],
                      [mask[expanded] for mask in masks])
        np.testing.assert_allclose(grouped_cbwc(groups, weights), direct)

    def test_quantities_adds_cumulant_ratios(self):
        values = np.array([[1.0, 2.0, 6.0, 8.0]])
        np.testing.assert_allclose(quantities(values), [[1, 2, 6, 8, 3, 4]])

    def test_bootstrap_class_with_no_weight_returns_nan(self):
        groups = prepare_groups([0, 2, 3], [1, 1, 2],
                                [np.array([True, True, False])])
        self.assertTrue(np.isnan(grouped_cbwc(groups, [0, 0, 1])).all())

    def test_notebook_dictionary_plot_api(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        values = np.array([[1, 2, 6, 8], [2, 3, 12, 15]])
        fig, axes = plot_cumulants({'True Npart': values}, [0, 50, 100])
        np.testing.assert_allclose(axes[5].lines[0].get_ydata(), [4, 5])
        plt.close(fig)


if __name__ == '__main__':
    unittest.main()
