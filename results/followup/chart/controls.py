"""Within-clip checks on the extracted plot trace. Requires only the standard library."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(newline="") as src:
        return list(csv.DictReader(src))


def write(name, rows):
    with (ROOT / name).open("w", newline="") as sink:
        out = csv.DictWriter(sink, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def jump(trace, x):
    left = [trace[i] for i in range(x - 12, x - 3) if i in trace]
    right = [trace[i] for i in range(x + 3, x + 12) if i in trace]
    if not left or not right:
        return None, len(left), len(right)
    return median(right) - median(left), len(left), len(right)


def borders(clip, row):
    bands = [(int(b["x0"]), int(b["x1"])) for b in read("segments.csv")
             if b["source"] == clip and b["frame"] == "0" and int(b["y"]) == row]
    result = {}
    for l, r in zip(bands, bands[1:]):
        x = (l[1] + r[0]) // 2
        mid_l, mid_r = sum(l) // 2, sum(r) // 2
        assert l[0] <= mid_l-12 < mid_l+11 <= l[1]
        assert r[0] <= mid_r-12 < mid_r+11 <= r[1]
        result[x] = dict(boundary=x, preceding_midpoint=mid_l, following_midpoint=mid_r)
    return result


def metrics(trace, x):
    delta, nl, nr = jump(trace, x)
    nearby = [jump(trace, x+i) for i in (-2, -1, 0, 1, 2)]
    complete_shifts = all(nl==nr==9 for d,nl,nr in nearby)
    finite = [d for d,_,_ in nearby if d is not None]
    return dict(x=x, delta_px=delta, n_left=nl, n_right=nr,
                complete_shifts=complete_shifts, min_shifted_delta=min(finite) if len(finite)==5 else None,
                max_shifted_delta=max(finite) if len(finite)==5 else None)


def run():
    traces = {}
    for r in read("trace.csv"):
        if r["y"]:
            traces.setdefault((r["clip"],int(r["frame"])), {})[int(r["x"])] = float(r["y"])
    for b in read("boundaries.csv"):
        trace = traces[b["clip"], int(b["frame"])]
        assert jump(trace, int(b["edge_x"]))[0] == float(b["change_px"])

    fine = borders("table", 1057)
    shared = set(borders("table", 973))
    assert len(fine) == 15 and shared == {408,740,1414} and shared < fine.keys()
    groups = {"fine_only": [x for x in fine if x not in shared], "shared": sorted(shared)}
    records, summary, pairs = [], [], []
    for clip, frames, strata, layout in [
            ("table", [0,439,878], groups, fine),
            ("bin", [0], {"single": list(borders("bin",889))}, borders("bin",889))]:
        for group, xs in strata.items():
            for frame in frames:
                for location in ("boundary", "preceding_midpoint", "following_midpoint"):
                    rows = []
                    for edge in xs:
                        v = metrics(traces[clip,frame], layout[edge][location])
                        rows.append(dict(clip=clip, frame=frame, group=group, edge_x=edge,
                                         location=location, **v))
                    records.extend(rows)
                    valid = [r for r in rows if r["delta_px"] is not None]
                    vals = [r["delta_px"] for r in valid]
                    summary.append(dict(clip=clip, frame=frame, group=group, location=location,
                                        n=len(rows), measurable=len(vals),
                                        all_18_pixels=sum(r["n_left"]+r["n_right"]==18 for r in valid),
                                        positive=sum(t>0 for t in vals),
                                        positive_over_5px=sum(t>5 for t in vals),
                                        median_delta_px=median(vals)))
            if clip=="table":
                for edge in xs:
                    views = {i:metrics(traces[clip,i], edge) for i in frames}
                    for a,b in [(0,878), (439,878)]:
                        v,w=views[a],views[b]
                        da,db=v["delta_px"],w["delta_px"]
                        complete=(v["n_left"]==v["n_right"]==w["n_left"]==w["n_right"]==9)
                        flip=da*db<0
                        robust=(v["complete_shifts"] and w["complete_shifts"] and
                                v["max_shifted_delta"] < -5 and w["min_shifted_delta"] > 5)
                        pairs.append(dict(group=group, edge_x=edge, frame_a=a, frame_b=b,
                                          delta_a_px=da, delta_b_px=db, opposite_sign=flip,
                                          complete_windows=complete,
                                          robust_negative_to_positive=robust))
    write("control-points.csv", records)
    write("controls.csv", summary)
    write("paired.csv", pairs)
    print("Verified all measured boundaries and generated", len(records), "location checks and",
          len(pairs), "paired comparisons.")


if __name__ == "__main__":
    run()
