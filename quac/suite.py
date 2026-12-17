"""Run the CPU comparison and exploratory exact-rank control, one local process per worker."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark import run


def jobs():
    for seed in range(5):
        for variant in ("quac", "bc", "shuffle"):
            yield dict(seed=seed, task="time", variant=variant)
    for seed in range(5):
        for task in ("noik", "sparse"):
            for variant in ("quac", "bc"):
                yield dict(seed=seed, task=task, variant=variant)
    for seed in range(5):
        for variant in ("naive", "binary", "returns", "mid"):
            yield dict(seed=seed, task="time", variant=variant)
    for seed in range(5):
        for variant in ("quac", "bc", "shuffle"):
            yield dict(seed=seed, task="pendulum", variant=variant,
                       episodes=200, tests=64, steps=3000)

    # Exploratory control added after seeing the initial reach results.
    for seed in range(5):
        yield dict(seed=seed, task="time", variant="exact")


def one(job):
    import torch
    torch.set_num_threads(1)
    run(**job)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", default="runs")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--tasks", nargs="+", default=["time", "noik", "sparse", "pendulum"],
                   choices=["time", "noik", "sparse", "pendulum"])
    args = p.parse_args()
    plan = [dict(**j, directory=args.directory) for j in jobs() if j["task"] in args.tasks]
    if any((Path(args.directory) / "{task}-{variant}-{seed}.json".format(**j)).exists()
           for j in plan):
        p.error("Choose a fresh output directory for this experiment.")
    if args.workers == 1:
        for j in plan:
            one(j)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, plan))


if __name__ == "__main__":
    main()
