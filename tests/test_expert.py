"""A synthetic cache fixture tests the VLA interface independently of a model."""

import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from quac import core
from quac.expert import Prefix, QuACExpert


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class ExpertTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.cfg = core.Config(obs_dim=8, chunk=2, act_dim=3, low=-1, high=0,
                               atoms=9, width=16, ema=0.25)
        self.net = QuACExpert(self.cfg, heads=2)
        self.prefix = Prefix(
            torch.randn(2, 5, 8, requires_grad=True), torch.randn(2, 5, 8, requires_grad=True),
            torch.tensor([[True, False, True, True, True], [True, True, False, True, True]]),
            torch.tensor([3, 4]),
        )
        self.next = Prefix(torch.randn(2, 3, 8), torch.randn(2, 3, 8),
                           torch.tensor([[True, True, True], [False, False, False]]))
        self.actions = torch.randn(2, 2, 3).tanh().requires_grad_()
        self.rewards = torch.tensor([-2 / 48, -26 / 48])
        self.discounts = torch.tensor([1.0, 0.0])

    def losses(self, model=None, **changes):
        batch = dict(prefix=self.prefix, next_prefix=self.next, actions=self.actions,
                     rewards=self.rewards, discounts=self.discounts)
        batch.update(changes)
        return (model or self.net).losses(**batch, generator=torch.Generator().manual_seed(14))

    def test_causal_boundary_padding_and_action_isolation(self):
        p, a = self.prefix, self.actions
        out = self.net(p, a)
        self.assertEqual(out.v.shape, (2, 9))
        self.assertEqual(out.q.shape, (2, 9))
        hidden = torch.tensor([[False, True, False, True, True],
                               [False, False, True, False, True]])
        changed = p._replace(keys=p.keys.masked_fill(hidden[..., None], float("nan")),
                             values=p.values.masked_fill(hidden[..., None], 1e5))
        torch.testing.assert_close(self.net(changed, a), out)
        torch.testing.assert_close(self.net(p).v, out.v)
        self.assertIsNone(self.net(p).q)
        torch.testing.assert_close(self.net(p, -a).v, out.v)
        self.assertFalse(torch.allclose(self.net(p, -a).q, out.q))
        self.assertFalse(torch.allclose(self.net(p._replace(values=2 * p.values), a).v, out.v))

    def test_gradients_ema_and_checkpoint(self):
        out = self.losses()
        self.assertTrue(torch.isfinite(out.loss))
        for x in (out.rank, out.condition, out.weight):
            self.assertEqual(x.shape, (2,))
            self.assertFalse(x.requires_grad)
        self.assertTrue(((out.condition >= 0) & (out.condition <= out.rank)).all())
        out.loss.backward()
        for x in (self.prefix.keys, self.prefix.values, self.actions, *self.net.ema.parameters()):
            self.assertIsNone(x.grad)
        for x in self.net.online.parameters():
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)
        before = self.net.ema.state_query.clone()
        with torch.no_grad():
            self.net.online.state_query.add_(1)
        torch.testing.assert_close(self.losses().rank, out.rank)
        self.net.update_ema()
        torch.testing.assert_close(self.net.ema.state_query, before + 0.25)
        fresh = QuACExpert(self.cfg, heads=2)
        fresh.load_state_dict(self.net.state_dict())
        torch.testing.assert_close(self.losses(fresh), self.losses())

    def test_future_changes_only_the_bootstrap(self):
        x = self.losses()
        y = self.losses(next_prefix=self.next._replace(values=self.next.values * 10))
        self.assertFalse(torch.allclose(x.q_loss, y.q_loss))
        z = self.losses(rewards=torch.tensor([0.0, -0.25]))
        for other in (y, z):
            for name in ("v_loss", "rank", "condition", "weight"):
                torch.testing.assert_close(getattr(other, name), getattr(x, name))

    def test_time_targets_match_core_and_terminals_ignore_next_cache(self):
        for kind in ("action", "returns"):
            net = QuACExpert(replace(self.cfg, critic=kind, ties="mid"), heads=2)
            logits = net(self.prefix, self.actions)
            q, v = logits.q.softmax(-1), logits.v.softmax(-1)
            with torch.no_grad():
                next_v = net(self.prefix).v.softmax(-1)
                tq, tv = core.target_distributions(
                    self.rewards, self.discounts, next_v, q, net.support, kind
                )
            out = self.losses(net, next_prefix=self.prefix)
            torch.testing.assert_close(out.q_loss, F.cross_entropy(logits.q, tq))
            torch.testing.assert_close(out.v_loss, F.cross_entropy(logits.v, tv))
            torch.testing.assert_close(out.rank, core.percentile(q @ net.support, v, net.support))
            all_done = self.losses(net, discounts=torch.zeros(2), next_prefix=None)
            expected = core.project(self.rewards, net.support)
            torch.testing.assert_close(all_done.q_loss, F.cross_entropy(logits.q, expected))

    def test_shape_and_visibility_guards(self):
        p = self.prefix
        with self.assertRaises(ValueError):
            QuACExpert(self.cfg, heads=3)
        for invalid in (p._replace(end=torch.tensor([0, 2])),
                        p._replace(end=torch.tensor([3, 6])),
                        p._replace(valid=p.valid.float()),
                        p._replace(values=p.values[:, :1])):
            with self.assertRaises(ValueError):
                self.net(invalid, self.actions)
        with self.assertRaises(ValueError):
            self.losses(actions=self.actions.flatten(1))
        with self.assertRaises(ValueError):
            self.losses(next_prefix=None)
        with self.assertRaises(ValueError):
            self.losses(discounts=torch.tensor([0.1, 1.5]))


if __name__ == "__main__":
    unittest.main()
