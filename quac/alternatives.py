"""Paired follow-up hypotheses with fresh training per seed. See ALTERNATIVES.md."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from .suite import one

ARM = ("bins", "drop", "slow", "shared", "win", "pit", "signed", "reject", "logtail", "marked", "decile",
       "power", "optimistic")
PENDULUM = tuple(x for x in ARM if x != "bins") + ("returns", "binary", "exact")


def plan():
    for task, variants in (("time", ARM), ("pendulum", PENDULUM)):
        for variant in variants:
            for seed in range(5):
                yield dict(task=task, variant=variant, seed=seed,
                           **(dict(episodes=200, tests=64) if task == "pendulum" else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = []
    for job in plan():
        stem = Path(args.directory) / "{task}-{variant}-{seed}".format(**job)
        if stem.with_suffix(".json").exists():
            if args.resume and all(stem.with_suffix(e).exists() for e in (".pt", ".npz")):
                continue
            parser.error(f"Output already exists for {stem}")
        jobs.append(dict(directory=args.directory, **job))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
