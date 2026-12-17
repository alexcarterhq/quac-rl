"""Run a paired training seed. All evaluation is strictly after training."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from . import reach
from .core import Config, train

GRID = (0.0, 0.3, 0.6, 0.9, 0.99)


def digest_data(table):
    h = hashlib.sha256()
    for key in sorted(table):
        arr = np.ascontiguousarray(table[key])
        h.update(f"{key}:{arr.dtype}:{arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def run(directory, seed, variant, task="time", steps=3000, episodes=4000,
        tests=512, batch=256, history=3, integration=8):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{task}-{variant}-{seed}"
    overrides = {
        "returns": dict(critic="returns"), "mid": dict(ties="mid"),
        "bins": dict(atoms=201), "drop": dict(unconditional=.3), "slow": dict(ema=.005),
        "shared": dict(critic="shared"), "win": dict(critic="returns", ranking="win"),
        "pit": dict(ranking="pit"), "optimistic": dict(critic="optimistic"),
    }
    mode = "quac" if variant in overrides else variant
    kwargs = overrides.get(variant, {})
    data_seed, test_seed, noise_seed = seed + 10000, seed + 20000, seed + 30000
    def observations(x):
        if task != "noik":
            return x
        # Remove both analytic target-joint deltas at every history step.
        parts = x.reshape(len(x), history, 10)
        return np.concatenate((parts[..., :6], parts[..., 8:]), -1).reshape(len(x), -1)

    if task in ("time", "sparse", "noik"):
        data = reach.generate(data_seed, episodes, history=history, timing=task != "sparse")
        for key in ("obs", "next_obs"):
            data[key] = observations(data[key])
        lo, hi = (-1., 0.) if task != "sparse" else (0., 1.)
    elif task == "pendulum":
        from . import pendulum
        history = 1
        data = pendulum.generate(data_seed, episodes)
        lo, hi = pendulum.SUPPORT
        kwargs["atoms"] = 201
    else:
        raise ValueError(task)
    c = Config(data["obs"].shape[1], *data["actions"].shape[1:], low=lo, high=hi,
               mode=mode, **kwargs)
    log = []
    model = train(data, c, seed=seed, steps=steps, batch=batch, callback=log.append)
    model.save(directory / (stem + ".pt"))
    grid = (0.,) if variant == "bc" else ((0., 1.) if variant in ("binary", "decile") else GRID)
    results, trajectories = {}, {}
    for q in grid:
        rng = torch.Generator().manual_seed(noise_seed)

        def policy(obs):
            return model.act(torch.from_numpy(observations(obs)), q, integration, generator=rng).numpy()

        if task == "pendulum":
            out = pendulum.evaluate(policy, test_seed, tests)
            results[str(q)] = {"return": float(out["returns"].mean())}
        else:
            out = reach.evaluate(policy, test_seed, tests, history=history)
            successes = int(out["success"].sum())
            trials = len(out["success"])
            results[str(q)] = dict(successes=successes, success=successes / trials,
                                    steps=float(out["steps"].mean()),
                                    distance=float(out["distance"].mean()),
                                    throughput=float(successes * 60 / (reach.DT * out["steps"].sum())))
        trajectories.update({f"{q}_{k}": v for k, v in out.items()})
    np.savez_compressed(directory / (stem + ".npz"), **trajectories)
    payload = dict(seed=seed, variant=variant, task=task, config=asdict(c), steps=steps,
                   episodes=episodes, transitions=len(data["obs"]), history=history,
                   test_episodes=tests, batch=batch, integration=integration,
                   data_seed=data_seed, test_seed=test_seed, noise_seed=noise_seed,
                   data_sha256=digest_data(data), log=log, results=results)
    (directory / (stem + ".json")).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(stem, {q: round(x.get("success", x.get("return")), 4) for q, x in results.items()}, flush=True)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", default="runs")
    p.add_argument("--task", choices=["time", "noik", "sparse", "pendulum"], default="time")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--variants", nargs="+", default=["quac", "bc"])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--episodes", type=int, default=4000)
    p.add_argument("--tests", type=int, default=512)
    p.add_argument("--history", type=int, default=3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--integration", type=int, default=8)
    args = vars(p.parse_args())
    torch.set_num_threads(1)
    seeds, variants = args.pop("seeds"), args.pop("variants")
    for seed in seeds:
        for variant in variants:
            run(seed=seed, variant=variant, **args)


if __name__ == "__main__":
    main()
