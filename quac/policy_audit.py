"""Measure the actions selected by each request using fresh simulated continuations.

The value of a candidate here comes from running the data-generating controller
after the first chunk. The trained Q cannot grade itself. No gradients or updates.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import reach
from .core import Agent, action_rank

BASE = ("quac", "binary", "bc", "shuffle", "naive", "returns", "mid", "exact")


def mc_cost(obs, actions, rng, rollouts=64):
    """Return integral costs [state,candidate,continuation] in units of one tick.

    Actions [B,K,2,2]. Common exogenous draws are shared across candidates,
    never across state rows or across Monte Carlo repetitions.
    """
    b, k = actions.shape[:2]
    if actions.shape != (b, k, 2, 2):
        raise ValueError("Expected two controls per two-joint chunk")
    initial = obs[:, -10:-8] * reach.HIGH
    target = initial + obs[:, -4:-2] * reach.HIGH
    remaining = np.rint(24 * obs[:, -1]).astype(int)
    if (remaining < 2).any() or (remaining > 24).any() or (remaining % 2).any():
        raise ValueError("Expected a valid chunk boundary")
    cost = np.broadcast_to((remaining + 24)[:, None, None], (b, k, rollouts)).copy()
    pos = initial[:, None, None, :]
    target = target[:, None, None, :]
    goal = reach.tip(target)
    for t in range(0, remaining.max(), 2):
        if t == 0:
            control = actions[:, :, None, :, :]
        else:
            # Same mixture and clipping as reach._behavior. Guidance depends
            # on the counterfactual joint position, not the logged trajectory.
            size = (b, 1, rollouts)
            guide = np.clip((target - pos) / (2 * reach.DT * reach.SPEED), -1, 1)
            mode = rng.random((*size, 1))
            random = rng.uniform(-1, 1, (*size, 2))
            noise = rng.normal(0, .09, (*size, 2, 2))
            command = np.where(mode < .5, guide, np.where(mode < .75, -.8 * guide, random))
            control = np.clip(command[..., None, :] + noise, -1, 1).astype(np.float32)
        for j in range(2):
            pos = np.clip(pos + reach.DT * reach.SPEED * control[..., j, :], reach.LOW, reach.HIGH)
            hit = np.linalg.norm(reach.tip(pos) - goal, axis=-1) <= reach.RADIUS
            tick = t + j + 1
            # First success wins. Later motion of a finished row is ignored.
            mask = hit & (tick <= remaining[:, None, None]) & (tick < cost)
            cost[mask] = tick
    return cost


def rank_bounds(values, reference):
    # Larger value is better. Rank the continuation MEANS, not individual outcomes.
    below = (values[:, :, None] > reference[:, None, :]).mean(-1)
    above = (values[:, :, None] >= reference[:, None, :]).mean(-1)
    return below, above


def mmd(a, b, bandwidth=.5):
    """Unbiased within-state squared MMD. The finite estimate may be negative."""
    def kernel(x, y):
        d = (x[:, :, None] - y[:, None, :]).reshape(len(x), x.shape[1], y.shape[1], -1)
        return np.exp(-(d**2).sum(-1) / (2 * bandwidth**2))
    def off(x):
        n = x.shape[1]
        return (kernel(x, x).sum((1, 2)) - n) / (n * (n - 1))
    return off(a) + off(b) - 2 * kernel(a, b).mean((1, 2))


@torch.no_grad()
def audit(base, follow, seed, variants, contexts=128, alternatives=64, rollouts=64, draws=16):
    data = reach.generate(seed + 60000, 256, history=3, timing=True)
    rng = np.random.default_rng(seed + 61000)
    ix = rng.choice(len(data["obs"]), contexts, replace=False)
    obs, logged = data["obs"][ix], data["actions"][ix]
    start = obs[:, -10:-8] * reach.HIGH
    goal = start + obs[:, -4:-2] * reach.HIGH
    refs = reach._behavior(rng, start.repeat(alternatives, axis=0),
                           goal.repeat(alternatives, axis=0), 2)
    refs = refs.reshape(contexts, alternatives, 2, 2)
    x = torch.from_numpy(obs)
    noise = torch.randn((contexts, draws, 2, 2), generator=torch.Generator().manual_seed(seed + 62000))
    # All candidate policies use paired noise. A single sample per context
    # enters the simulator. The full set enters the distribution distance.
    candidates = [logged]
    keys = [("logged", 0.)]
    distances = [float(mmd(refs[:, :draws], refs[:, draws:2*draws]).mean())]
    # Evaluate the proposal and the CDF separately. No new critic is fitted.
    # The frozen independent BC model is an implementable proposal. Knowing
    # the actual simulator's behavior sampler is diagnostic-only information.
    clone = Agent.load(base / f"time-bc-{seed}.pt")
    tiled = x.repeat_interleave(alternatives, 0)
    proposals = clone.act(tiled, 0., generator=torch.Generator().manual_seed(seed + 64000))
    predictions = {}

    for name in variants:
        model = Agent.load((base if name in BASE else follow) / f"time-{name}-{seed}.pt")
        z = model.features(x)
        eq = model.q(torch.cat((z, torch.from_numpy(logged).flatten(1)), -1)).softmax(-1)
        ev = model.v(z).softmax(-1)
        predicted = action_rank(eq, ev, model.support, .5, model.cfg.ranking)
        def comparative(a):
            states = z.repeat_interleave(alternatives, dim=0)
            logits = model.q(torch.cat((states, a.reshape(len(states), -1)), -1))
            scores = (logits.softmax(-1) @ model.support).view(contexts, alternatives)
            logs = (eq @ model.support)[:, None]
            return ((scores < logs).float() + .5 * (scores == logs).float()).mean(1).numpy()

        predictions[name] = (predicted.numpy(), (eq @ model.support).numpy(),
                             comparative(torch.from_numpy(refs)), comparative(proposals))
        grid = (0.,) if name == "bc" else ((0., 1.) if name in ("binary", "decile")
                                          else (0., .01, .3, .6, .9, .99))
        for q in grid:
            actions = model.act(x.repeat_interleave(draws, dim=0), q, noise=noise.flatten(0, 1))
            actions = actions.numpy().reshape(contexts, draws, 2, 2)
            candidates.append(actions[:, 0])
            distances.append(float(mmd(actions, refs[:, :draws]).mean()))
            keys.append((name, q))
    all_a = np.concatenate([refs, np.stack(candidates, 1)], axis=1)
    # Process a few states at a time so memory scales with the state block.
    g = np.random.default_rng(seed + 63000)
    costs = np.concatenate([mc_cost(obs[i:i+8], all_a[i:i+8], g, rollouts)
                            for i in range(0, contexts, 8)])
    def ranks(cost):
        values = -cost.mean(-1) / 48
        lo, hi = rank_bounds(values[:, alternatives:], values[:, :alternatives])
        return values, lo, hi, (lo + hi) / 2
    values, lo, hi, mid = ranks(costs)
    left = ranks(costs[..., :rollouts // 2])[3]
    right = ranks(costs[..., rollouts // 2:])[3]
    records = []
    for i, (name, q) in enumerate(keys):
        score = dict(seed=seed, variant=name, q=q, rank=mid[:, i].mean(),
                     low=lo[:, i].mean(), high=hi[:, i].mean(),
                     split_mae=np.abs(left[:, i] - right[:, i]).mean(),
                     action_mmd2=distances[i], expected_cost=-48 * values[:, alternatives+i].mean(),
                     below90=(hi[:, i] < .9).mean(), above90=(lo[:, i] >= .9).mean())
        if q == 0 and name in predictions:
            pred_r, pred_q, true_sampler, bc_sampler = predictions[name]
            score.update(mc_rank_mae=np.abs(pred_r - mid[:, 0]).mean(),
                         mc_value_mae=np.abs(pred_q - values[:, alternatives]).mean(),
                         known_sampler_mae=np.abs(true_sampler - mid[:, 0]).mean(),
                         bc_sampler_mae=np.abs(bc_sampler - mid[:, 0]).mean(),
                         fitted_above90=(pred_r >= .9).mean())
        records.append(score)
    return records


def main():
    from .alternatives import ARM
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--follow", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", nargs="+", default=BASE + ARM)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for seed in range(5):
        rows.extend(audit(args.base, args.follow, seed, args.variants))
        print("Audited", seed, flush=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
