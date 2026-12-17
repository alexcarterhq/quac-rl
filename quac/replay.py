"""Re-evaluate saved policies on their original paired resets without training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import reach
from .core import Agent


def check(root, run, q):
    root = Path(root)
    cfg = json.loads((root / (run + ".json")).read_text())
    model = Agent.load(root / (run + ".pt"))
    if str(float(q)) not in cfg["results"]:
        raise ValueError(f"{run} has no recorded reference for q={q}")
    rng = torch.Generator().manual_seed(cfg["noise_seed"])

    def policy(obs):
        if cfg["task"] == "noik":
            frames = obs.reshape(len(obs), cfg["history"], 10)
            obs = np.concatenate([frames[..., :6], frames[..., 8:]], -1).reshape(len(obs), -1)
        return model.act(torch.from_numpy(obs), q, cfg["integration"], generator=rng).numpy()

    options = dict(seed=cfg["test_seed"], episodes=cfg["test_episodes"])
    if cfg["task"] == "pendulum":
        from . import pendulum
        output = pendulum.evaluate(policy, **options)
    else:
        output = reach.evaluate(policy, history=cfg["history"], **options)
    with np.load(root / (run + ".npz"), allow_pickle=False) as recorded:
        for k, array in output.items():
            np.testing.assert_allclose(array, recorded[f"{float(q)}_{k}"], atol=2e-6, rtol=1e-5)
    return cfg["test_episodes"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("runs"))
    p.add_argument("--run", default="time-quac-0")
    p.add_argument("--q", type=float, default=.9)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Check original study")
    group.add_argument("--followup", action="store_true", help="Check follow-up study")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.all or args.followup:
        from .suite import jobs
        from .alternatives import plan
        pairs = []
        for j in (plan() if args.followup else jobs()):
            name = "{task}-{variant}-{seed}".format(**j)
            reference = json.loads((args.directory / (name + ".json")).read_text())
            pairs.extend((name, float(q)) for q in reference["results"])
    else:
        pairs = [(args.run, args.q)]
    count = 0
    for run, q in pairs:
        count += check(args.directory, run, q)
        print(f"{run}, q={q} matched", flush=True)
    print(f"Verified {count:,} episode replays in {len(pairs)} evaluations")


if __name__ == "__main__":
    main()
