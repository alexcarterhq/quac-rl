"""Fit QuAC to a local offline transition table. No environment is required."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .core import Config, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="NPZ with obs, actions, rewards, discounts, next_obs")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--support", nargs=2, required=True, type=float, metavar=("LOW", "HIGH"))
    p.add_argument("--atoms", type=int, default=51)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", default="quac", choices=["quac", "bc", "binary", "naive", "exact", "shuffle",
                                                       "signed", "marked", "decile", "logtail", "reject", "power"])
    p.add_argument("--critic", default="action", choices=["action", "returns", "shared", "optimistic"])
    p.add_argument("--ranking", default="cdf", choices=["cdf", "win", "pit"])
    p.add_argument("--unconditional", default=.25, type=float)
    p.add_argument("--ema", default=.02, type=float)
    args = p.parse_args()
    if args.checkpoint.exists():
        p.error("Output file already exists")
    torch.set_num_threads(1)
    with np.load(args.data, allow_pickle=False) as archive:
        d = {k: archive[k] for k in ("obs", "actions", "rewards", "discounts", "next_obs")}
    if d["actions"].ndim != 3 or d["obs"].ndim != 2:
        p.error("Use obs [N,D] and actions [N,chunk,act_dim]")
    c = Config(d["obs"].shape[1], *d["actions"].shape[1:], low=args.support[0],
               high=args.support[1], atoms=args.atoms, mode=args.mode, critic=args.critic, ranking=args.ranking,
               unconditional=args.unconditional, ema=args.ema)
    model = train(d, c, steps=args.steps, seed=args.seed, device=args.device, batch=args.batch,
                  callback=lambda record: print(json.dumps(record)))
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.checkpoint)


if __name__ == "__main__":
    main()
