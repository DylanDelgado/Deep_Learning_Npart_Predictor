"""Numerical guarantees for the empirical volume-response demonstration."""

import unittest

import numpy as np

from notebooks.volume_response import cumulants, fit_volume_weights, scan_volume_response


class VolumeResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(419)
        cls.volume = np.rint(np.clip(rng.normal(100, 15, 30000), 35, 165))
        # Nonlinear correlations and volume-dependent noise exercise the empirical mixture.
        cls.protons = np.rint(25 + 7 * np.sin(cls.volume / 12)
                              + (cls.volume - 100)**2 / 200
                              + rng.normal(size=cls.volume.size) * cls.volume / 30)
        cls.scan = scan_volume_response(cls.volume, cls.protons, n_design=6, seed=11)

    def weights(self, result):
        return result["volume_weights"][np.searchsorted(result["support"], self.volume)]

    def test_grouped_cumulants_match_direct_empirical_mixture(self):
        self.assertEqual(len(self.scan["results"]), 13)
        for result in self.scan["results"]:
            self.assertTrue(result["accepted"], result["message"])
            weights = self.weights(result)
            mean = np.average(self.protons, weights=weights)
            centered = self.protons - mean
            m2, m3, m4 = [np.average(centered**j, weights=weights) for j in (2, 3, 4)]
            expected = [mean, m2, m3, m4 - 3 * m2**2]
            np.testing.assert_allclose(result["proton_cumulants"], expected, atol=1e-8, rtol=1e-10)

    def test_targets_match_and_unvaried_moments_stay_fixed(self):
        baseline_shape = self.scan["baseline"]["achieved_shape"]
        for index, result in enumerate(self.scan["results"]):
            k = cumulants(self.volume, self.weights(result))
            shape = [np.sqrt(k[1]), k[2] / k[1]**1.5, k[3] / k[1]**2]
            self.assertAlmostEqual(k[0], self.volume.mean(), places=6)
            np.testing.assert_allclose(shape, result["target_shape"], atol=1e-6, rtol=1e-6)
            if 1 <= index <= 6:
                axis = (index - 1) // 2
                sign = -1 if index % 2 else 1
                expected = baseline_shape.copy()
                expected[axis] += sign * self.scan["design_half_width"][axis]
                np.testing.assert_allclose(result["target_shape"], expected, atol=1e-12)

    def test_event_weights_preserve_protons_at_each_volume(self):
        result = fit_volume_weights(self.volume, self.scan["results"][4]["target_shape"])
        self.assertTrue(result["fit_ok"])
        weights = result["event_weights"]
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(weights.mean(), 1.0, places=12)
        self.assertAlmostEqual(result["ess"], weights.sum()**2 / (weights @ weights), places=7)
        for volume in result["support"]:
            mask = self.volume == volume
            self.assertTrue(np.all(weights[mask] == weights[mask][0]))
            np.testing.assert_allclose(cumulants(self.protons[mask], weights[mask]),
                                       cumulants(self.protons[mask]), atol=1e-8, rtol=1e-9)

    def test_infeasible_targets_and_invalid_volume_are_rejected(self):
        self.assertFalse(fit_volume_weights(self.volume, [15, 0, -3])["fit_ok"])
        self.assertFalse(fit_volume_weights(self.volume, [15, 0, 0], mean=1000)["fit_ok"])
        # Absolute raw moments alone can appear matched near a discrete point mass.
        tiny = fit_volume_weights(np.repeat(np.arange(5), 100), [1e-4, 0, 0])
        self.assertFalse(tiny["fit_ok"])
        for bad in ([], [1, 1, 1], [0, 1, 2, 3], [0, 1, 2, 3, np.nan],
                    [-1, 0, 1, 2, 3], [0, 1, 2, 3, 4.5], [[0, 1, 2, 3, 4]]):
            with self.subTest(volume=bad), self.assertRaises(ValueError):
                fit_volume_weights(bad, [1, 0, 0])

    def test_constant_observable_and_effective_statistics_cut(self):
        scan = scan_volume_response(self.volume, np.full(self.volume.size, 7.0), n_design=0)
        self.assertEqual(len(scan["results"]), 7)
        for result in scan["results"]:
            self.assertTrue(result["accepted"])
            np.testing.assert_array_equal(result["proton_cumulants"], [7, 0, 0, 0])
        strict = scan_volume_response(self.volume, self.protons, n_design=0, min_ess_fraction=1)
        self.assertTrue(strict["baseline"]["accepted"])
        for result in strict["results"][1:]:
            self.assertTrue(result["fit_ok"])
            self.assertFalse(result["accepted"])
            self.assertTrue(np.isnan(result["proton_cumulants"]).all())


if __name__ == "__main__":
    unittest.main()
