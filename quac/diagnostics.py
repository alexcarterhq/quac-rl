"""Post hoc checks for the time-cost arm. These never update model weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from . import reach
from .core import Agent, percentile


def guide(obs):
    error = obs[:, -4:-2] * reach.HIGH
    command = np.clip(error / (2 * reach.DT * reach.SPEED), -1, 1)
    return np.repeat(command[:, None, :], 2, axis=1)


def guide_metrics(seed):
    out = reach.evaluate(guide, 20000 + seed, 512, history=3)
    return dict(guide_success=float(out["success"].mean()),
                guide_throughput=float(600 * out["success"].sum() / out["steps"].sum()))


@torch.no_grad()
def calibration(model, seed, contexts=256, alternatives=128):
    """Compare the learned V-CDF to draws from the known data generator.

    Both sides score alternative actions with the same learned Q. This
    diagnoses the rank estimator, and cannot validate Q against a true oracle.
    """
    rng = np.random.default_rng(seed + 50000)
    data = reach.generate(seed + 40000, 256, history=3, timing=True)
    ix = rng.choice(len(data["obs"]), contexts, replace=False)
    obs, action = data["obs"][ix], data["actions"][ix]
    z = model.features(torch.from_numpy(obs))
    def score(feat, a):
        inputs = torch.cat([feat, torch.from_numpy(a).flatten(1)], dim=-1)
        return model.q(inputs).softmax(-1) @ model.support

    current = score(z, action)
    fitted = percentile(current, model.v(z).softmax(-1), model.support)
    joint = obs[:, -10:-8] * reach.HIGH
    goal = joint + obs[:, -4:-2] * reach.HIGH
    a = reach._behavior(rng, joint.repeat(alternatives, axis=0),
                        goal.repeat(alternatives, axis=0), 2)
    sampled = score(z.repeat_interleave(alternatives, dim=0), a).view(contexts, alternatives)
    empirical = ((sampled < current[:, None]).float() +
                 0.5 * (sampled == current[:, None]).float()).mean(1)
    return dict(rank_mae=float((fitted - empirical).abs().mean()),
                rank_correlation=float(torch.corrcoef(torch.stack((fitted, empirical)))[0, 1]),
                fitted_tail90=float((fitted >= 0.9).float().mean()),
                sampled_tail90=float((empirical >= 0.9).float().mean()))


def run(root, destination):
    torch.set_num_threads(1)
    all_rows = []
    for seed in range(5):
        model = Agent.load(Path(root) / f"time-quac-{seed}.pt")
        row = dict(seed=seed, **guide_metrics(seed), **calibration(model, seed))
        all_rows.append(row)
    means = {k: float(np.mean([r[k] for r in all_rows])) for k in all_rows[0] if k != "seed"}
    payload = dict(contexts_per_seed=256, alternatives_per_context=128, means=means, rows=all_rows)
    Path(destination).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(means)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", default="runs")
    p.add_argument("--output", default="results/diagnostics.json")
    args = p.parse_args()
    run(args.directory, args.output)
