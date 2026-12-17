"""Build a portable release archive containing just study outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("runs"))
    p.add_argument("--archive", type=Path, default=Path("quac-cpu-v0.1.0.zip"))
    args = p.parse_args()
    runs = [json.loads(line) for line in Path("results/runs.jsonl").read_text().splitlines()]
    paths = []
    for run in runs:
        name = "{task}-{variant}-{seed}".format(**run)
        if json.loads((args.directory / (name + ".json")).read_text()) != run:
            raise ValueError(f"Run metadata differ for {name}")
        paths.extend(args.directory / (name + suffix) for suffix in (".json", ".pt", ".npz"))
    if len(paths) != 225 or len(set(paths)) != len(paths):
        raise ValueError("Unexpected run count")
    with zipfile.ZipFile(args.archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in paths:
            info = zipfile.ZipInfo("runs/" + path.name, (2026, 12, 17, 0, 0, 0))
            z.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    print(hashlib.sha256(args.archive.read_bytes()).hexdigest(), args.archive.name)


if __name__ == "__main__":
    main()
