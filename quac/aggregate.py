"""Audit pairing, summarize every planned seed, and export compact site data."""
import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .benchmark import GRID
from .suite import jobs


def mean(xs):
    return float(np.mean(xs))


def metric_summary(xs):
    a = np.array(xs, dtype=np.float64)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), seeds=a.tolist())


def intervals(difference):
    # The unit of replication is a training seed. With n=5 the t interval
    # uses four degrees of freedom. No per-episode pseudo-replication.
    a = np.array(difference, dtype=np.float64)
    if len(a) != 5:
        raise ValueError("This summary expects five paired seeds")
    half = 2.7764451051977987 * a.std(ddof=1) / np.sqrt(5)
    return dict(delta=mean(a), lower=mean(a) - half, upper=mean(a) + half, differences=a.tolist())


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def aggregate(root, destination):
    root, destination = Path(root), Path(destination)
    out = destination / "results"
    out.mkdir(exist_ok=True, parents=True)
    docs = destination / "docs"
    docs.mkdir(exist_ok=True, parents=True)
    runs, metrics, episodes, paths = [], [], [], {}
    seen, groups = {}, defaultdict(list)
    for job in jobs():
        task, mode, seed = job["task"], job["variant"], job["seed"]
        key = f"{task}-{mode}-{seed}"
        r = json.loads((root / (key + ".json")).read_text())
        if any(r["test_episodes" if k == "tests" else k] != val for k, val in job.items()) or r["steps"] != 3000 or r["batch"] != 256:
            raise ValueError(f"Settings mismatch in {key}")
        n = r["test_episodes"]
        if (n, r["episodes"], r["history"], r["integration"]) != (
                (64, 200, 1, 8) if task == "pendulum" else (512, 4000, 3, 8)):
            raise ValueError(f"Unexpected rollout settings in {key}")
        pair = (r["data_sha256"], r["test_seed"], r["noise_seed"], n)
        if seen.setdefault((task, seed), pair) != pair:
            raise ValueError(f"Unpaired data in {key}")
        qs = (0.,) if mode == "bc" else ((0., 1.) if mode == "binary" else GRID)
        if list(r["results"]) != list(map(str, qs)):
            raise ValueError(f"Missing conditions in {key}")
        runs.append(r)
        with np.load(root / (key + ".npz"), allow_pickle=False) as raw:
            for q in qs:
                def read(k):
                    a = raw[f"{q}_{k}"]
                    if len(a) != n or not np.isfinite(a).all():
                        raise ValueError(key)
                    return a

                row = dict(task=task, variant=mode, seed=seed, q=q, trials=n)
                stats = dict(success="", throughput="", steps="", distance="", returns="", upright="")
                if task == "pendulum":
                    ret, up = read("returns"), read("upright")
                    stats.update(returns=mean(ret), upright=mean(up))
                    np.testing.assert_allclose(stats["returns"], r["results"][str(q)]["return"])
                    for i in range(n):
                        episodes.append(dict(**row, trial=i, success="", steps="", distance="",
                                             returns=float(ret[i]), upright=float(up[i])))
                else:
                    success, steps, dist = read("success"), read("steps"), read("distance")
                    joints, goal = read("joints"), read("goal")
                    layout = (joints[:, 0].tobytes(), goal.tobytes())
                    if seen.setdefault(("reset", seed), layout) != layout:
                        raise ValueError(f"Unpaired initial states in {key}")
                    np.testing.assert_equal(success.astype(bool), dist <= .055)
                    stats.update(success=mean(success), steps=mean(steps), distance=mean(dist),
                                 throughput=float(600 * success.sum() / steps.sum()))
                    for name in ("success", "steps", "distance", "throughput"):
                        np.testing.assert_allclose(stats[name], r["results"][str(q)][name], rtol=1e-5)
                    for i in range(n):
                        episodes.append(dict(**row, trial=i, success=int(success[i]), steps=int(steps[i]),
                                             distance=float(dist[i]), returns="", upright=""))
                    if seed == 0:
                        # Fixed first 12, including failures. Never pick the best episode.
                        paths[f"{task}:{mode}:{q:g}"] = [
                            dict(goal=goal[i].astype(float).round(6).tolist(),
                                 path=joints[i, :steps[i]+1].astype(float).round(6).tolist(),
                                 success=int(success[i])) for i in range(12)]
                row.update(stats)
                row["tail90"] = mean([l["tail_90"] for l in r["log"][-4:]])
                metrics.append(row)
                groups[(task, mode, q)].append(row)
    summary = []
    for (task, mode, q), group in groups.items():
        group.sort(key=lambda r: r["seed"])
        if [x["seed"] for x in group] != list(range(5)):
            raise ValueError("Missing seed")
        entry = dict(task=task, variant=mode, q=q)
        for k in ("success", "steps", "distance", "throughput", "returns", "upright", "tail90"):
            if group[0][k] != "":
                entry[k] = metric_summary([row[k] for row in group])
        summary.append(entry)

    changes = []
    for task in ("time", "noik", "sparse", "pendulum"):
        for k in (("returns",) if task == "pendulum" else ("success", "throughput")):
            def series(m, q):
                return np.array([r[k] for r in groups[task, m, q]])

            comparisons = [("quac", .9, "quac", .0), ("quac", .9, "bc", .0),
                           ("quac", .0, "bc", .0)]
            if task in ("time", "pendulum"):
                comparisons += [("quac", .9, "shuffle", .9), ("shuffle", .9, "shuffle", 0.)]
            if task == "time":
                comparisons += [("quac", .9, m, q) for m, q in
                                [("binary", 1.), ("naive", .9), ("returns", .9), ("mid", .9), ("exact", .9)]]
            for a, x, b, y in comparisons:
                changes.append(dict(task=task, metric=k, left=a, q_left=x, right=b, q_right=y,
                                    **intervals(series(a, x) - series(b, y))))
    (out / "metrics.csv").write_bytes(csv_bytes(metrics))
    (out / "episodes.csv.gz").write_bytes(gzip.compress(csv_bytes(episodes), mtime=0))
    (out / "runs.jsonl").write_text("".join(encode(row) + "\n" for row in runs))
    (out / "summary.json").write_text(json.dumps(dict(summary=summary, paired=changes),
                                                 indent=2, allow_nan=False) + "\n")
    (docs / "study.js").write_text("window.STUDY=" + encode(dict(summary=summary, paired=changes,
            paths=paths, runs=len(runs), trials=len(episodes))) + ";\n")
    print(len(runs), "runs,", len(metrics), "evaluations,", len(episodes), "episodes")
    return summary, changes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", default="runs")
    p.add_argument("--destination", default=".")
    args = p.parse_args()
    aggregate(args.directory, args.destination)
