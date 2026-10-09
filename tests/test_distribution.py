import unittest

import torch

from models.distribution import soft_cdf


class DistributionTests(unittest.TestCase):
    def test_chunked_target_cdf_matches_full_calculation(self):
        values = torch.tensor([-2.0, -0.2, 0.3, 1.4, 3.0])
        centers = torch.linspace(-4, 4, 31)
        expected = torch.sigmoid((centers[None, :] - values[:, None]) / 0.08).mean(0)
        actual = soft_cdf(values, centers, chunk_size=2)
        torch.testing.assert_close(actual, expected)

    def test_cdf_penalty_target_is_full_sample_not_batch_conditioned(self):
        values = torch.tensor([-2.0, -1.0, 1.0, 2.0])
        centers = torch.tensor([-1.0, 0.0, 1.0])
        full = soft_cdf(values, centers)
        first_batch = soft_cdf(values[:2], centers)
        self.assertFalse(torch.allclose(full, first_batch))


if __name__ == '__main__':
    unittest.main()
