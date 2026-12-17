import unittest

import numpy as np

from quac.reach import generate


class TimingTest(unittest.TestCase):
    def test_time_return_and_left_padding(self):
        horizon = 23
        n = 96
        timing = generate(99, n, horizon=horizon, history=3, timing=True)
        sparse = generate(99, n, horizon=horizon)
        self.assertEqual(timing["obs"].shape[1], 30)
        self.assertEqual(np.sum(timing["discounts"] == 0), n)
        np.testing.assert_equal(timing["discounts"] == 0, sparse["discounts"] == 0)
        np.testing.assert_equal(timing["actions"], sparse["actions"])
        np.testing.assert_equal(timing["obs"][:, -10:], sparse["obs"])
        np.testing.assert_equal(timing["obs"][:n], np.tile(sparse["obs"][:n], (1, 3)))
        np.testing.assert_equal(timing["next_obs"][:, :20], timing["obs"][:, 10:])
        elapsed = np.rint((timing["obs"][:, -1] - timing["next_obs"][:, -1]) * horizon)
        failed = (sparse["discounts"] == 0) & (sparse["rewards"] == 0)
        self.assertTrue(failed.any() and (~failed).any())
        np.testing.assert_allclose(-timing["rewards"] * 2 * horizon, elapsed + failed * horizon)
        # Nonterminal transitions, in time-major order, are exactly the next
        # rows after the initial reset batch. No histories cross episode ends.
        np.testing.assert_equal(timing["next_obs"][timing["discounts"] > 0], timing["obs"][n:])


if __name__ == "__main__":
    unittest.main()
