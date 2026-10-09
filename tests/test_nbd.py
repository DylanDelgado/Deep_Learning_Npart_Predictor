import unittest

import numpy as np

from generators.glauber.nbd_fitting import fit_nbd, generate_nbd_multiplicity


class NBDTests(unittest.TestCase):
    def test_fit_recovers_synthetic_mixture_instead_of_stopping_at_initial_guess(self):
        npart = np.tile([10, 30, 50, 100, 200], 2000)
        ncoll = np.tile([5, 20, 50, 150, 500], 2000)
        observed = generate_nbd_multiplicity(npart, ncoll, .25, .9, 1.8)
        result = fit_nbd(observed, npart, ncoll)
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.x, [.25, .9, 1.8], rtol=.15, atol=.03)


if __name__ == '__main__':
    unittest.main()
