"""Numerical, training and inference checks on tiny CPU tensors."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from quac import core


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class ValueTest(unittest.TestCase):
    def test_two_hot_endpoint_clipping_and_round_trip(self):
        support = torch.linspace(-1, 1, 5)
        values = torch.tensor([-2.0, -1.0, -0.75, 0.0, 0.875, 1.0, 2.0])
        projected = core.project(values, support)
        torch.testing.assert_close(projected.sum(1), torch.ones_like(values))
        torch.testing.assert_close(projected @ support, values.clamp(-1, 1))
        torch.testing.assert_close(projected[2], torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(projected[4], torch.tensor([0.0, 0.0, 0.0, 0.25, 0.75]))
        torch.testing.assert_close(core.project(support, support), torch.eye(5))

    def test_categorical_projection_preserves_clipped_moment(self):
        support = torch.linspace(-1, 0, 11)
        values = torch.tensor([[-1.5, -0.92, 0.4], [-0.92, -0.92, -0.06]])
        mass = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.7, 0.2]])
        projected = core.project(values, support, mass)
        self.assertTrue((projected >= 0).all())
        torch.testing.assert_close(projected.sum(1), torch.ones(2))
        expected = (values.clamp(-1, 0) * mass).sum(1)
        torch.testing.assert_close(projected @ support, expected)

    def test_td_mean_and_return_distributions_are_distinct(self):
        support = torch.tensor([-1.0, 0.0, 1.0])
        next_v = torch.tensor([[0.25, 0.5, 0.25]]).repeat(2, 1)
        current_q = torch.tensor([[0.5, 0.0, 0.5], [0.0, 0.25, 0.75]])
        args = (torch.tensor([0.0, 0.75]), torch.tensor([0.5, 0.75]),
                next_v, current_q, support)
        q, v = core.target_distributions(*args, "action")
        means = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.25, 0.75]])
        torch.testing.assert_close(q, means)
        torch.testing.assert_close(v, means)
        # The second return distribution has its top atom clipped at +1.
        q, v = core.target_distributions(*args, "returns")
        expected = torch.tensor([[0.125, 0.75, 0.125], [0.0, 0.375, 0.625]])
        torch.testing.assert_close(q, expected)
        torch.testing.assert_close(v, current_q)

    def test_terminal_mask_removes_bootstrap_in_both_modes(self):
        rewards = torch.tensor([-0.5, -0.5, 1.5])
        # Extreme but different next states must give identical first two targets.
        next_v = torch.eye(3)[[0, 2, 1]]
        support = torch.tensor([-1.0, 0.0, 1.0])
        expected = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
        for kind in ("action", "returns"):
            with self.subTest(kind=kind):
                q, _ = core.target_distributions(
                    rewards, torch.zeros(3), next_v, torch.eye(3), support, kind
                )
                torch.testing.assert_close(q, expected)


class ConditioningTest(unittest.TestCase):
    def test_midrank_interpolation_and_state_dependence(self):
        support = torch.tensor([0.0, 0.5, 1.0])
        scores = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 0.5])
        population = torch.tensor([[0.4, 0.0, 0.6]]).repeat(6, 1)
        population[-1] = torch.tensor([0.8, 0.0, 0.2])
        observed = core.percentile(scores, population, support)
        expected = torch.tensor([0.2, 0.3, 0.4, 0.55, 0.7, 0.8])
        torch.testing.assert_close(observed, expected)

    def test_randomized_ties_cover_the_tail(self):
        # A discrete reference population has four lows and six highs.
        # Evenly spaced tie fractions yield ten evenly spaced percentiles.
        scores = torch.tensor([0.0] * 4 + [1.0] * 6)
        population = torch.tensor([[0.4, 0.6]]).repeat(10, 1)
        fractions = torch.cat([(torch.arange(n) + 0.5) / n for n in (4, 6)])
        rank = core.percentile(scores, population, torch.tensor([0.0, 1.0]), fractions)
        torch.testing.assert_close(rank, (torch.arange(10) + 0.5) / 10)
        self.assertEqual((rank > 0.9).sum().item(), 1)

    def test_bc_gate_and_exact_rank_ablation(self):
        ranks = torch.tensor([0.0, 1.0, 0.25, 0.75])
        draws = torch.tensor([[0.1, 0.4], [0.2, 0.8], [0.4, 0.1], [0.6, 0.2]])
        for mode in ("quac", "naive", "exact", "binary", "shuffle", "bc"):
            with self.subTest(mode=mode):
                q, weight = core.labels(ranks, mode, 0.25, draws)
                torch.testing.assert_close(q[:2], torch.zeros(2))
                torch.testing.assert_close(weight[:2], torch.ones(2))
                if mode == "exact":
                    torch.testing.assert_close(q[2:], ranks[2:])
                    torch.testing.assert_close(weight, torch.ones(4))
                if mode == "bc":
                    torch.testing.assert_close(q, torch.zeros(4))
                    torch.testing.assert_close(weight, torch.ones(4))
                if mode == "binary":
                    torch.testing.assert_close(q[2:], torch.tensor([0.0, 1.0]))
                    torch.testing.assert_close(weight[2:], torch.tensor([0.0, 2.0]))

    def test_importance_correction_removes_inverse_rank_bias(self):
        # At q < 1/8, both ranks should be equally represented. Uniform q
        # below each rank samples the lower rank three times as often here.
        ranks = torch.tensor([0.25, 0.75]).repeat_interleave(12)
        u = ((torch.arange(12) + 0.5) / 12).repeat(2)
        draws = torch.stack([torch.full_like(u, 0.75), u], 1)
        for mode, expected in (("naive", [6.0, 2.0]), ("quac", [3.0, 3.0])):
            with self.subTest(mode=mode):
                q, weights = core.labels(ranks, mode, 0.25, draws)
                torch.testing.assert_close(q, ranks * u)
                mass = (weights * (q < 0.125)).reshape(2, 12).sum(1)
                torch.testing.assert_close(mass, torch.tensor(expected))


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.config = core.Config(obs_dim=2, chunk=2, act_dim=1, width=12, atoms=7)
        self.data = {
            "obs": torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 2.0], [1.0, 2.0]]),
            "actions": torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.1, 0.4], [0.2, -0.3]])[..., None],
            "rewards": torch.tensor([0.0, 0.25, 0.0, 1.0]),
            "discounts": torch.tensor([0.9, 0.9, 0.0, 0.0]),
            "next_obs": torch.tensor([[1.0, 2.0]]).repeat(4, 1),
        }

    def test_euler_direction_endpoints_clipping_and_no_critic_at_inference(self):
        net = core.Agent(self.config)
        obs = self.data["obs"][:2].requires_grad_()
        noise = torch.tensor([[[0.0], [-1.0]], [[0.25], [1.0]]])
        times = []

        def velocity(z, cond, x, t):
            times.append(t[0, 0].item())
            return (0.5 - cond[:, :1]).expand_as(x)

        with patch.object(net, "velocity", side_effect=velocity), \
                patch.object(net.q, "forward", side_effect=AssertionError("Q at inference")), \
                patch.object(net.v, "forward", side_effect=AssertionError("V at inference")):
            out = net.act(obs, torch.tensor([0.0, 1.0]), steps=4, noise=noise)
        self.assertEqual(times, [1.0, 0.75, 0.5, 0.25])
        self.assertFalse(out.requires_grad)
        torch.testing.assert_close(out, torch.tensor([[[-0.5], [-1.0]], [[0.75], [1.0]]]))
        for q in (-0.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                net.act(obs, q)

    def test_only_tokens_backpropagate_to_encoder(self):
        # Disconnect only the token input inside the real training loop.
        # Any gradient left on the encoder would reveal a second path.
        class DetachedTokens(core.Agent):
            def __init__(self, config):
                super().__init__(config)
                self.tokens.register_forward_pre_hook(
                    lambda module, args: (args[0].detach(),)
                )

        def has_gradient(module):
            return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())

        direct = core.train(self.data, self.config, seed=42, steps=1, batch=16)
        self.assertTrue(has_gradient(direct.encoder))
        with patch.object(core, "Agent", DetachedTokens):
            isolated = core.train(self.data, self.config, seed=42, steps=1, batch=16)
        self.assertTrue(all(p.grad is None for p in isolated.encoder.parameters()))
        for head in (isolated.q, isolated.v, isolated.flow, isolated.tokens):
            self.assertTrue(has_gradient(head))

    def test_same_seed_training_and_checkpoint_replay(self):
        log = []
        first = core.train(self.data, self.config, seed=12, steps=8, batch=16, callback=log.append)
        second = core.train(self.data, self.config, seed=12, steps=8, batch=16)
        self.assertEqual([x["step"] for x in log], [1, 8])
        for k, t in first.state_dict().items():
            self.assertTrue(torch.isfinite(t).all(), k)
            self.assertTrue(torch.equal(t, second.state_dict()[k]), k)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.pt"
            first.save(path)
            restored = core.Agent.load(path)
        self.assertEqual(restored.cfg, self.config)
        self.assertFalse(restored.training)
        for q in (0.0, 0.9):
            x = first.act(self.data["obs"], q, noise=self.data["actions"])
            y = restored.act(self.data["obs"], q, noise=self.data["actions"])
            self.assertTrue(torch.equal(x, y))

    def test_invalid_offline_inputs(self):
        for key, bad in [("obs", float("nan")), ("actions", -1.1), ("discounts", 1.01)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                core.tensors({**self.data, key: torch.full_like(self.data[key], bad)})


if __name__ == "__main__":
    unittest.main()
