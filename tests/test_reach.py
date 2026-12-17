"""Contract checks for offline chunks and the paired reaching evaluation."""

import unittest

import numpy as np

from quac import reach


class ReachTest(unittest.TestCase):
    def test_kinematics(self):
        poses = [[0, 0], [np.pi / 2, np.pi / 2], [np.pi, -np.pi]]
        expected = [[0.80, 0], [-0.35, 0.45], [-0.10, 0]]
        np.testing.assert_allclose(reach.tip(poses), expected, atol=1e-6)

    def test_offline_contract(self):
        episodes = 128
        table = reach.generate(17, episodes)
        n = len(table["obs"])
        self.assertEqual(table["obs"].shape, (n, 10))
        self.assertEqual(table["next_obs"].shape, (n, 10))
        self.assertEqual(table["actions"].shape, (n, 2, 2))
        self.assertEqual(table["rewards"].shape, (n,))
        self.assertEqual(table["discounts"].shape, (n,))
        self.assertTrue((np.abs(table["actions"]) <= 1).all())
        self.assertEqual(np.sum(table["discounts"] == 0), episodes)
        self.assertGreater(np.sum(table["rewards"] > 0), 0)
        self.assertLess(np.sum(table["rewards"] > 0), episodes)
        duplicate = reach.generate(17, episodes)
        for name, value in table.items():
            self.assertEqual(value.dtype, np.float32)
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_array_equal(value, duplicate[name])
        self.assertFalse(np.array_equal(table["obs"], reach.generate(18, episodes)["obs"]))

    def test_chunk_replay_including_early_success_and_partial_final_chunk(self):
        horizon, chunk, gamma = 23, 3, 0.83
        data = reach.generate(9, 256, horizon, chunk, gamma)
        obs, next_obs = data["obs"], data["next_obs"]
        state = obs[:, :2] * reach.HIGH
        goal = obs[:, 2:4]
        np.testing.assert_allclose(goal, reach.tip(state + obs[:, 6:8] * reach.HIGH), atol=1e-6)
        np.testing.assert_allclose(goal - reach.tip(state), obs[:, 4:6], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(obs[:, 4:6], axis=1), obs[:, 8], atol=1e-6)

        remaining = np.rint(obs[:, 9] * horizon).astype(int)
        num_steps = np.zeros(len(obs), dtype=int)
        hit = np.zeros(len(obs), dtype=bool)
        for action in data["actions"].transpose(1, 0, 2):
            move = (~hit) & (num_steps < remaining)
            state[move] += reach.SPEED * reach.DT * action[move]
            state = np.clip(state, reach.LOW, reach.HIGH)
            num_steps += move
            hit |= np.linalg.norm(reach.tip(state) - goal, axis=1) <= reach.RADIUS
        self.assertTrue(np.any(hit & (num_steps < chunk)))
        self.assertTrue(np.any(hit & (num_steps > 1)))
        self.assertTrue(np.any((~hit) & (num_steps < chunk)))
        np.testing.assert_allclose(state, next_obs[:, :2] * reach.HIGH, atol=1e-6)
        np.testing.assert_allclose(remaining - num_steps, next_obs[:, 9] * horizon, atol=2e-6)
        np.testing.assert_array_equal(goal, next_obs[:, 2:4])
        np.testing.assert_allclose(data["rewards"], hit * gamma ** (num_steps - 1))
        ongoing = (~hit) & (num_steps < remaining)
        np.testing.assert_allclose(data["discounts"], ongoing * gamma**num_steps)

    def test_paired_control_and_stopping(self):
        def guide(obs):
            delta = obs[:, 6:8] * reach.HIGH
            return np.repeat((delta / (2 * reach.DT * reach.SPEED))[:, None], 2, axis=1)

        calls = []

        def idle(obs):
            calls.append(obs.shape)
            return np.zeros((len(obs), 2, 2))

        guided = reach.evaluate(guide, 27, 128)
        stationary = reach.evaluate(idle, 27, 128)
        self.assertEqual(calls, [(128, 10)] * 12)
        np.testing.assert_array_equal(guided["goal"], stationary["goal"])
        np.testing.assert_array_equal(guided["joints"][:, 0], stationary["joints"][:, 0])
        self.assertTrue(guided["success"].all())
        self.assertFalse(stationary["success"].any())
        self.assertTrue((stationary["steps"] == 24).all())
        joints = guided["joints"]
        self.assertEqual(joints.shape, (128, 25, 2))
        self.assertTrue(((joints >= reach.LOW) & (joints <= reach.HIGH)).all())
        motion = np.abs(np.diff(joints, axis=1))
        self.assertTrue((motion <= reach.DT * reach.SPEED + 1e-6).all())
        self.assertTrue((motion[np.arange(24) >= guided["steps"][:, None]] == 0).all())
        distance = np.linalg.norm(reach.tip(joints) - guided["goal"][:, None], axis=2)
        np.testing.assert_array_equal((distance <= reach.RADIUS).argmax(axis=1), guided["steps"])
        np.testing.assert_array_equal(distance[:, -1], guided["distance"])

    def test_bad_inputs(self):
        for kwargs in (dict(chunk=0), dict(horizon=0), dict(gamma=-0.1), dict(gamma=1.1)):
            with self.assertRaises(ValueError):
                reach.generate(7, 1, **kwargs)
        for actions in (np.zeros((2, 2)), np.full((1, 2, 2), np.nan)):
            with self.assertRaises(ValueError):
                reach.evaluate(lambda _: actions, 7, 1)


if __name__ == "__main__":
    unittest.main()
