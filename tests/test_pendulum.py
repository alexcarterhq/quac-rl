"""Check the optional benchmark against individual Gymnasium environments."""

import importlib.util
import unittest

import numpy as np

from quac import pendulum


@unittest.skipUnless(importlib.util.find_spec("gymnasium"), "requires optional Gymnasium")
class PendulumTest(unittest.TestCase):
    def test_offline_exact_replay_and_time_limit(self):
        import gymnasium as gym

        seed, episodes = 61, 3
        data = pendulum.generate(seed, episodes)
        duplicate = pendulum.generate(seed, episodes)
        self.assertEqual(data["obs"].shape, (600, 3))
        self.assertEqual(data["actions"].shape, (600, 1, 1))
        for key, array in data.items():
            self.assertEqual(array.dtype, np.float32)
            np.testing.assert_array_equal(array, duplicate[key])
        self.assertTrue((np.abs(data["actions"]) <= 1).all())
        # All transitions bootstrap, even the final truncated step of each run.
        np.testing.assert_array_equal(data["discounts"], np.full(600, 0.97, np.float32))
        np.testing.assert_array_equal(data["obs"][episodes:], data["next_obs"][:-episodes])
        env = gym.make("Pendulum-v1")
        self.addCleanup(env.close)
        seeds = pendulum.reset_seeds(seed, episodes)
        for i, reset_seed in enumerate(seeds):
            obs, _ = env.reset(seed=reset_seed)
            for step in range(200):
                j = step * episodes + i
                np.testing.assert_array_equal(obs, data["obs"][j])
                obs, reward, terminated, truncated, _ = env.step(data["actions"][j, 0] * 2)
                np.testing.assert_array_equal(obs, data["next_obs"][j])
                self.assertEqual(np.float32(reward), data["rewards"][j])
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 199)

    def test_batched_evaluation_returns_unscaled_reward(self):
        import gymnasium as gym

        seed, episodes = 20, 4
        calls = []

        def policy(obs):
            calls.append(obs.shape)
            return pendulum.guide(obs)

        summary = pendulum.evaluate(policy, seed, episodes)
        self.assertEqual(calls, [(episodes, 3)] * 200)
        env = gym.make("Pendulum-v1")
        self.addCleanup(env.close)
        for i, reset_seed in enumerate(pendulum.reset_seeds(seed, episodes)):
            obs, _ = env.reset(seed=reset_seed)
            total, upright = 0.0, 0
            for _ in range(200):
                action = 2 * pendulum.guide(obs[None])[0, 0]
                obs, reward, _, _, _ = env.step(action)
                total += reward
                upright += int(abs(np.arctan2(obs[1], obs[0])) <= 0.2 and abs(obs[2]) <= 1)
            self.assertAlmostEqual(summary["returns"][i], total, places=6)
            self.assertEqual(summary["upright"][i], upright / 200)

    def test_parameters_and_actions(self):
        for kwargs in (dict(horizon=201), dict(chunk=2), dict(gamma=-0.1)):
            with self.assertRaises(ValueError):
                pendulum.generate(1, 3, **kwargs)
        with self.assertRaises(ValueError):
            pendulum.evaluate(lambda _: np.full((2, 1, 1), np.nan), 4, 2)
        with self.assertRaises(ValueError):
            pendulum.evaluate(lambda _: np.zeros((2, 1)), 4, 2)


if __name__ == "__main__":
    unittest.main()
