"""Validate both studies, join the intervention diagnostics, and write follow-up tables."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .aggregate import intervals, csv_bytes, encode
from .alternatives import plan
from .benchmark import GRID
from .suite import jobs


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def paired(groups, task, name, q, control, anchor):
    return intervals(np.array(groups[task, name, q]) - groups[task, control, anchor])


def collect(base, follow, tasks):
    # Order by seed before constructing any paired differences.
    specs = [(base, j) for j in jobs()] + [(follow, j) for j in plan()]
    paired_data, starts, groups = {}, {}, defaultdict(list)
    logs, table = [], []
    for root, job in sorted(specs, key=lambda pair: pair[1]["seed"]):
        seed, task, name = (job[k] for k in ("seed", "task", "variant"))
        if task not in tasks:
            continue
        key = f"{task}-{name}-{seed}"
        meta = json.loads((root / (key + ".json")).read_text())
        if any(meta["test_episodes" if k == "tests" else k] != v for k, v in job.items()):
            raise ValueError("Job mismatch " + key)
        n = 512 if task == "time" else 64
        actual = [meta[k] for k in ("steps", "batch", "test_episodes", "integration",
                                    "data_seed", "test_seed", "noise_seed")]
        if actual != [3000, 256, n, 8, 10000 + seed, 20000 + seed, 30000 + seed]:
            raise ValueError("Protocol mismatch " + key)
        sha = meta["data_sha256"]
        if paired_data.setdefault((seed, task), sha) != sha:
            raise ValueError("Offline data mismatch " + key)
        if root == follow:
            logs.append(meta)
        grid = (0.,) if name == "bc" else ((0., 1.) if name in ("binary", "decile") else GRID)
        if list(meta["results"]) != list(map(str, grid)):
            raise ValueError("Missing condition " + key)
        with np.load(root / (key + ".npz"), allow_pickle=False) as raw:
            for q in grid:
                def read(item):
                    a = raw[f"{q}_{item}"]
                    if len(a) != n or not np.isfinite(a).all():
                        raise ValueError(f"Bad array for {key} at {q}")
                    return a

                record = meta["results"][str(q)]
                if task == "time":
                    success, steps = read("success"), read("steps")
                    reset = (read("joints")[:, 0].tobytes(), read("goal").tobytes())
                    if starts.setdefault(seed, reset) != reset:
                        raise ValueError("Different resets " + key)
                    np.testing.assert_equal(success.astype(bool), read("distance") <= .055)
                    np.testing.assert_allclose(success.mean(), record["success"])
                    value = float(600 * success.sum() / steps.sum())
                    np.testing.assert_allclose(value, record["throughput"], rtol=1e-5)
                else:
                    value = float(read("returns").mean())
                    np.testing.assert_allclose(value, record["return"])
                g = groups[task, name, q]
                if seed != len(g):
                    raise ValueError("Missing or duplicate seed " + key)
                g.append(value)
                table.append(dict(task=task, variant=name, seed=seed, q=q, metric=value,
                                  success=record.get("success", ""), trials=n,
                                  source="follow" if root == follow else "base",
                                  sampled_scores=len(meta["log"]) * meta["batch"],
                                  sampled_above90=sum(round(entry["tail_90"] * meta["batch"])
                                                      for entry in meta["log"])))
    return groups, table, logs


def rows_for(groups, ranks):
    summaries = []
    for task, name in sorted({key[:2] for key in groups}):
        high = 0. if name == "bc" else (1. if name in ("binary", "decile") else .9)
        grid = sorted(q for t, v, q in groups if (t, v) == (task, name))
        metric = {str(q): float(np.mean(groups[task, name, q])) for q in grid}
        if len(grid) >= 4:
            curve = np.array([groups[task, name, q] for q in GRID[:4]])
            increasing = int((np.diff(curve, axis=0) > 0).all(0).sum())
        else:
            increasing = None
        row = dict(task=task, variant=name, endpoint=high, values=metric, increasing=increasing,
                   gain=paired(groups, task, name, high, name, 0.),
                   versus_bc=paired(groups, task, name, high, "bc", 0.),
                   versus_original=paired(groups, task, name, high, "quac", .9))
        if task == "time":
            samples = [x for x in ranks if x["variant"] == name]
            expected = [0., .01, .3, .6, .9, .99] if len(grid) > 2 else grid
            if sorted((int(r["seed"]), float(r["q"])) for r in samples) != [
                (i, q) for i in range(5) for q in expected
            ]:
                raise ValueError("Incomplete counterfactual evaluation " + name)
            row["counterfactual"] = {}
            for q in expected:
                select = [x for x in samples if float(x["q"]) == q]
                row["counterfactual"][str(q)] = {
                    k: float(np.mean([float(x[k]) for x in select])) for k in select[0]
                    if k not in ("variant", "seed", "q") and select[0][k]
                }
        summaries.append(row)
    return summaries


def site_content(rows, chart):
    points = read_csv(chart / "control-points.csv")
    edges = []
    for frame in (0, 439, 878):
        subset = sorted((r for r in points if r["frame"] == str(frame) and
                         r["group"] == "fine_only" and r["location"] == "boundary"),
                        key=lambda r: int(r["x"]))
        if len(subset) != 12:
            raise ValueError("Incomplete chart measurements")
        edges.append([int(float(r["delta_px"]) > 0) for r in subset])
    return "window.FOLLOWUP=" + encode(rows) + ";\nwindow.EDGES=" + encode(edges) + ";\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--follow", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/followup"))
    p.add_argument("--site", type=Path, default=Path("docs/followup.js"))
    args = p.parse_args()
    groups, table, logs = collect(args.base, args.follow, ("time", "pendulum"))
    ranks = read_csv(args.out / "ranks.csv")
    rows = rows_for(groups, ranks)
    for row in rows:
        five = [x for x in table if (x["task"], x["variant"], x["q"]) ==
                (row["task"], row["variant"], 0.)]
        for k in ("sampled_scores", "sampled_above90"):
            row[k] = sum(x[k] for x in five)
    guidance = read_csv(args.out / "guidance.csv")
    if len(guidance) != 510 or len(logs) != 140 or len(rows) != 39:
        raise ValueError("Unexpected sizes")
    seen = set()
    for r in guidance:
        key = tuple(r[k] for k in ("variant", "seed", "q", "integration", "beta"))
        if key in seen:
            raise ValueError("Duplicate guidance evaluation")
        seen.add(key)
        if (int(r["integration"]), float(r["beta"])) == (8, 1.):
            baseline = groups["time", r["variant"], float(r["q"])][int(r["seed"])]
            np.testing.assert_allclose(float(r["throughput"]), baseline, rtol=1e-5)
    (args.out / "metrics.csv").write_bytes(csv_bytes(table))
    (args.out / "runs.jsonl").write_text("".join(encode(r) + "\n" for r in logs))
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    args.site.write_text(site_content(rows, args.out / "chart"))
    new = [r for r in table if r["source"] == "follow"]
    print(len(logs), "new models,", len(new), "evaluations,", sum(r["trials"] for r in new), "episodes")


if __name__ == "__main__":
    main()
