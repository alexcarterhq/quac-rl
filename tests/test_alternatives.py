"""Mechanism tests for the follow-up. Test endpoints separately from performance."""
import unittest

import numpy as np
import torch

from quac import core, reach
from quac.alternatives import plan
from quac.policy_audit import mc_cost, mmd, rank_bounds


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class Labels(unittest.TestCase):
    def test_signed_keeps_negative_examples_rejection_drops_them(self):
        r = torch.tensor([.1, .5, .9, .9])
        d = torch.tensor([[.6, .4], [.6, .4], [.6, .9], [.1, .4]])
        signed, w = core.labels(r, "signed", .25, d)
        torch.testing.assert_close(signed, torch.tensor([-.4, .4, .9, 0.]))
        torch.testing.assert_close(w, torch.ones_like(w))
        q, w = core.labels(r, "reject", .25, d)
        torch.testing.assert_close(q, signed.abs())
        torch.testing.assert_close(w, torch.tensor([0., 2., 2., 1.]))
        model = core.Agent(core.Config(1, 1, 1, mode="signed"))
        self.assertFalse(torch.equal(*model.condition(signed[:2])))
        with self.assertRaises(ValueError):
            model.act(torch.zeros(1, 1), -.4)

    def test_marked_preserves_bc_atom(self):
        q, _ = core.labels(torch.zeros(2), "marked", .25, torch.tensor([[.1, .7], [.9, .7]]))
        self.assertEqual(q[0], 0)
        self.assertGreater(q[1], 0)
        m = core.Agent(core.Config(1, 1, 1, mode="marked"))
        self.assertLess(m.condition(q)[0, 2], -.99)
        self.assertGreater(m.condition(q)[1, 2], 0)

    def test_logtail_integration_and_edges(self):
        # At r=.75, the weighted mass below q=.5 is ln(2), independent of r.
        n = 4000
        draws = torch.stack([torch.ones(n), (torch.arange(n) + .5) / n], -1)
        for r in (.75, .9375, 1.):
            q, w = core.labels(torch.full((n,), r), "logtail", .25, draws)
            self.assertTrue((q <= r).all() and torch.isfinite(w).all())
            self.assertAlmostEqual(float((w * (q < .5)).mean()), np.log(2), delta=.003)
        q, w = core.labels(torch.zeros(n), "logtail", .25, draws)
        self.assertEqual(float((q + w).sum()), 0)

    def test_order_statistic_density(self):
        r = (torch.arange(1000) + .5) / 1000
        draws = torch.ones(1000, 2)
        draws[:, 1] = .9 / .99
        _, w = core.labels(r, "power", .25, draws)
        self.assertAlmostEqual(float(w.mean()), 1., places=5)
        self.assertAlmostEqual(float((w * r).mean()), 10 / 11, places=5)
        draws[:, 1] = 0
        _, w = core.labels(r, "power", .25, draws)
        torch.testing.assert_close(w, torch.ones_like(w))

    def test_decile_cutoff_and_weight(self):
        q, w = core.labels(torch.tensor([.1, .9, .91]), "decile", .25, torch.ones(3, 2))
        torch.testing.assert_close(q, torch.tensor([0., 0., 1.]))
        torch.testing.assert_close(w, q * 10)


class Value(unittest.TestCase):
    def test_pairwise_vs_rank_of_mean(self):
        z = torch.tensor([0., .5, 1.])
        q = torch.tensor([[.25, 0., .75]])
        v = torch.tensor([[.5, .5, 0.]])
        self.assertAlmostEqual(core.action_rank(q, v, z, .5, "win").item(), .8125)
        self.assertAlmostEqual(core.action_rank(q, v, z, .5, "cdf").item(), .875)
        self.assertAlmostEqual(core.action_rank(q, q, z, .5, "win").item(), .5)

    def test_pit_midrank_ties(self):
        v = torch.full((4, 2), .5)
        q = torch.tensor([[0., 1.], [1., 0.], [1., 0.], [.5, .5]])
        r = core.action_rank(q, v, torch.tensor([0., 1.]), .5, "pit")
        torch.testing.assert_close(r, torch.tensor([.875, .25, .25, .625]))

    def test_different_bootstraps_and_terminal_mask(self):
        z = torch.tensor([0., .5, 1.])
        args = (torch.tensor([0., .5]), torch.tensor([1., 0.]),
                torch.tensor([[.6, 0., .4]]).repeat(2, 1), torch.eye(3)[:2], z)
        q, v = core.target_distributions(*args, "shared")
        torch.testing.assert_close(q, v)
        torch.testing.assert_close(q, torch.tensor([[.6, 0., .4], [0., 1., 0.]]))
        q, v = core.target_distributions(*args, "optimistic")
        torch.testing.assert_close(q, torch.eye(3)[[2, 1]])
        torch.testing.assert_close(v, torch.eye(3)[:2])


class Counterfactual(unittest.TestCase):
    def test_terminal_costs_and_chunk_execution(self):
        start = np.array([[0., 1.]], dtype=np.float32)
        goal = start + np.array([[.32, 0.]], dtype=np.float32)
        obs = reach._observe(start, goal, np.array([2 / 24]))
        a = np.array([[[[1., 0.], [1., 0.]], [[0., 0.], [0., 0.]]]], dtype=np.float32)
        costs = mc_cost(obs, a, np.random.default_rng(9), rollouts=5)
        np.testing.assert_array_equal(costs[0, 0], np.full(5, 2))
        np.testing.assert_array_equal(costs[0, 1], np.full(5, 26))

    def test_common_noise_and_tie_bounds(self):
        obs = reach.generate(1, 3, history=3, timing=True)["obs"][:3]
        a = np.zeros((3, 2, 2, 2), dtype=np.float32)
        costs = mc_cost(obs, a, np.random.default_rng(9), rollouts=32)
        np.testing.assert_array_equal(costs[:, 0], costs[:, 1])
        lo, hi = rank_bounds(np.array([[1.]]), np.array([[0., 1., 1., 2.]]))
        self.assertEqual((lo.item(), hi.item()), (.25, .75))
        np.testing.assert_array_equal(mmd(a, a), np.zeros(3))

    def test_paired_plan(self):
        jobs = list(plan())
        self.assertEqual(len(jobs), 140)
        self.assertEqual(len({(j["task"], j["variant"], j["seed"]) for j in jobs}), 140)
        for task, name in {(j["task"], j["variant"]) for j in jobs}:
            self.assertEqual([j["seed"] for j in jobs if (j["task"], j["variant"]) == (task, name)],
                             list(range(5)))


class ExactLaws(unittest.TestCase):
    def test_discrete_density_correction_and_bc_alias(self):
        from quac.identification import laws
        rows = {(row["variant"], row["q"]): row for row in laws()}
        for q in (0., .3, .6, .9):
            self.assertAlmostEqual(rows["tail", q]["mean_rank"], (1 + q) / 2)
            self.assertAlmostEqual(rows["power", q]["mean_rank"], 1 / (2 - q), places=6)
            self.assertAlmostEqual(rows["grid_corrected", q]["mean_rank"],
                                   rows["grid_accept", q]["mean_rank"])
        self.assertLess(rows["grid_uniform_label", 0.]["mean_rank"], .25)
        self.assertAlmostEqual(rows["grid_bc_separate", 0.]["total_variation_bc"], 0)
        self.assertGreater(rows["grid_with_bc_alias", 0.]["total_variation_bc"], 0)

    def test_return_and_action_distributions_disagree_without_fit_error(self):
        from quac.identification import stochastic
        s = stochastic()
        np.testing.assert_allclose(s["action_mean_midrank"], [.25, .75])
        np.testing.assert_allclose(s["return_midrank_of_mean"], [.30, .55])
        np.testing.assert_allclose(s["probability_of_win"], [.45, .55])


if __name__ == "__main__":
    unittest.main()
