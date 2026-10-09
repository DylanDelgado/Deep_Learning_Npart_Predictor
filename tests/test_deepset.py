import unittest
from unittest.mock import patch

import numpy as np
import torch

from models import deepset


class DeepSetTests(unittest.TestCase):
    def test_global_penalty_batches_mix_multiplicities_and_prediction_is_invariant(self):
        rng = np.random.default_rng(5)
        events = [rng.normal(size=(i + 1, 3)).astype(np.float32) for i in range(32)]
        batches = []
        forward = deepset.DeepSet.forward

        def record(self, particles, mask, counts):
            batches.append(counts.detach().cpu().numpy().copy())
            return forward(self, particles, mask, counts)

        with patch('torch.cuda.is_available', return_value=False):
            with patch.object(deepset.DeepSet, 'forward', record):
                model = deepset.train(events, np.arange(32), histogram_weight=1,
                                      epochs=1, batch_size=8)
            # Narrow contiguous multiplicity buckets would span only 7 counts.
            raw_batches = [batch * float(model.count_scale) + float(model.count_mean)
                           for batch in batches]
            self.assertTrue(all(np.ptp(batch) > 8 for batch in raw_batches))
            first = deepset.predict(model, events, batch_size=8)
            shuffled = [event[rng.permutation(len(event))] for event in events]
            second = deepset.predict(model, shuffled, batch_size=8)
            self.assertTrue(np.isfinite(first).all())
            np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
