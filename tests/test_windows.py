import unittest

import torch

from quac.windows import time_targets


class WindowTest(unittest.TestCase):
    def test_nested_windows_and_failure(self):
        # One logged prefix, three labels. Only the long goal bootstraps.
        args = torch.tensor([4, 4, 4]), torch.tensor([2, 2, 2]), torch.tensor([5, 6, 24])
        out = time_targets(*args, torch.tensor([True, False, True]), scale=48., failure=24.)
        torch.testing.assert_close(out.executed, torch.tensor([1, 2, 2]))
        torch.testing.assert_close(out.discount, torch.tensor([0., 0., 1.]))
        torch.testing.assert_close(out.reward, -torch.tensor([1., 26., 2.]) / 48.)

    def test_complete_window_return_invariant_to_chunking(self):
        for width in (1, 2, 4):
            start = torch.arange(0, 7, width)
            out = time_targets(start, start * 0 + width, start * 0 + 7, start >= 0, scale=10.)
            self.assertAlmostEqual(float(out.reward.sum()), -.7, places=6)
            self.assertEqual(int(out.discount.sum()), len(start) - 1)

    def test_no_invalid_labels(self):
        u = torch.ones(1)
        for end, flag in [(u, u.bool()), (2*u, u), (u * torch.nan, u.bool())]:
            with self.assertRaises(ValueError):
                time_targets(u, u, end, flag, scale=1.)
