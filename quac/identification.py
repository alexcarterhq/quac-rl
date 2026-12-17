"""Finite, exactly ranked control for label semantics. No trained critic or policy."""
import argparse
from pathlib import Path
import numpy as np

from .aggregate import csv_bytes


def laws(n=10000, bins=101):
    """Uniform logged action mass. Action i has deterministic reward (i+.5)/n.

    The first discrete request uses threshold .0001 and the last .9999 as
    in qGDP. We additionally report what happens if BC shares the lowest
    code, or has a separate token. These are distinct implementations.
    """
    ranks = (np.arange(n) + .5) / n
    tau = np.linspace(0, 1, bins)
    tau[0], tau[-1] = .0001, .9999
    count = np.searchsorted(tau, ranks, side="left")
    for q in (0., .3, .6, .9):
        index = round(q * (bins - 1))
        # Weight of the requested label for each action, up to constants.
        proposal = (count > index) / count.clip(min=1)
        grid_tail = (count > index).astype(float)
        k = 1 / (1 - q)
        tail = (ranks >= q).astype(float)
        weights = {
            "tail": tail,
            "power": k * ranks**(k-1),
            "direct_bin": ((ranks >= q) & (ranks < q + .1)).astype(float),
            "marked_bin": np.ones(n) if q == 0 else ((ranks >= q) & (ranks < q + .1)).astype(float),
            "grid_uniform_label": proposal,
            "grid_corrected": proposal * count,
            "grid_with_bc_alias": .75 * proposal + .25 * float(q == 0),
            "grid_bc_separate": np.ones(n) if q == 0 else proposal,
            "grid_accept": grid_tail,
        }
        for mode, w in weights.items():
            p = w / w.sum()
            yield dict(variant=mode, q=q, mean_rank=float(p @ ranks),
                       total_variation_bc=float(.5 * np.abs(p - 1/n).sum()),
                       below_request=float(p[ranks < q].sum()),
                       top_decile_mass=float(p[ranks >= .9].sum()))


def stochastic():
    """A one-step two-action counterexample. Both actions are equally likely.

    The risky action pays 1 with probability .4, else 0. The safe action
    always pays .5. Neither Q's mean nor the behavior V mean is estimated.
    """
    atoms = np.array([0., .4, .5, 1.])
    q = np.array([[.6, 0., 0., .4], [0., 0., 1., 0.]])
    v = q.mean(0)
    cdf = v.cumsum() - v / 2
    means = q @ atoms
    return {"action_mean_midrank": ((means[:, None] > means).mean(1) +
                                    .5 * (means[:, None] == means).mean(1)),
            "return_midrank_of_mean": np.interp(means, atoms, cdf),
            "probability_of_win": q @ cdf}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "known_ranks.csv").write_bytes(csv_bytes(list(laws())))
    rows = [dict(rule=k, risky=float(x[0]), safe=float(x[1])) for k, x in stochastic().items()]
    (args.out / "stochastic.csv").write_bytes(csv_bytes(rows))


if __name__ == "__main__":
    main()
