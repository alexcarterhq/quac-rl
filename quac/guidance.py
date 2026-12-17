"""Inference-only sensitivity on the original time-cost arm, with fixed resets and noise."""
import argparse
import csv
from pathlib import Path

import torch
from . import reach
from .core import Agent


@torch.no_grad()
def guided(model, obs, q, steps, beta, generator):
    """Linear combination at each Euler step. All heads and feedback rates stay fixed."""
    if beta == 1 or q == 0:
        return model.act(obs, q, steps, generator=generator)
    n = len(obs)
    noise = torch.randn(n, model.cfg.chunk, model.cfg.act_dim, generator=generator)
    x = noise.flatten(1)
    z = model.features(obs)
    pos = model.condition(obs.new_full((n,), q))
    null = model.condition(obs.new_zeros((n,)))
    for i in range(steps):
        t = obs.new_full((n, 1), 1 - i / steps)
        v0 = model.velocity(z, null, x, t)
        v1 = model.velocity(z, pos, x, t)
        x = x - (v0 + beta * (v1 - v0)) / steps
    return x.reshape_as(noise).clamp(-1, 1)


def run(base, follow):
    torch.set_num_threads(1)
    for seed in range(5):
        for variant in ("quac", "logtail", "marked", "signed", "returns", "power"):
            source = base if variant in ("quac", "returns") else follow
            model = Agent.load(source / f"time-{variant}-{seed}.pt")
            for q in (0., .3, .6, .9):
                settings = [(8, 1.), (10, 1.)]
                if q != 0:
                    settings += [(8, 1.5), (8, 2.), (8, 2.5)]
                for steps, beta in settings:
                    rng = torch.Generator().manual_seed(30000 + seed)

                    def policy(obs):
                        return guided(model, torch.from_numpy(obs), q, steps, beta, rng).numpy()

                    out = reach.evaluate(policy, 20000 + seed, 512, history=3)
                    yield dict(seed=seed, variant=variant, q=q, integration=steps, beta=beta,
                               success=float(out["success"].mean()),
                               throughput=float(600 * out["success"].sum() / out["steps"].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--follow", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("w", newline="") as f:
        for i, row in enumerate(run(args.base, args.follow)):
            if i == 0:
                writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if (i + 1) % 102 == 0:
                f.flush()
                print(i + 1, "evaluations", flush=True)


if __name__ == "__main__":
    main()
