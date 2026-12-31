"""Recalculate descriptive paper results from compact, numeric extracts."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from revla.calibration import weighted95
from revla.metrics import recovery, retention, write_gap


def read(name):
    with Path(__file__).with_name(name + ".csv").open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def report():
    groups = defaultdict(dict)
    for row in read("recovery"):
        tasks = groups[row["condition"]]
        key = int(row["task"])
        if key in tasks:
            raise ValueError("duplicate task")
        tasks[key] = tuple(int(row[k]) for k in ("pixel", "representation", "pixel_only"))
    if len(groups) != 8 or any(set(g) != set(range(10)) for g in groups.values()):
        raise ValueError("incomplete recovery panel")
    table = {k: recovery(g.values()) for k, g in groups.items()}
    episodes = defaultdict(list)
    for row in read("calibration"):
        episodes[int(row["task"]), row["episode"]].append(row)
    cal = {
        k: weighted95(
            [[float(r[k]) for r in group] for group in episodes.values()],
            tasks=[t for t, _ in episodes],
        )
        for k in ("token", "pooled")
    }
    dev = read("development")

    def outcomes(arm):
        return {(r["task"], r["slot"]): int(r[arm]) for r in dev}

    if len(outcomes("A")) != len(dev):
        raise ValueError("duplicate state")
    paired = {k: retention(outcomes("A"), outcomes(k)) for k in "BWTP"}
    # These retrospective feature thresholds are NOT the clean rollout thresholds above.
    features = defaultdict(list)
    for r in read("features"):
        features[r["source"], int(r["task"])].append(
            tuple(float(r[k]) for k in ("token", "pooled", "relative"))
        )
    thresholds = [
        weighted95([[row[j] for row in features["I", t]] for t in range(8)])["threshold"]
        for j in (0, 1)
    ]
    gaps = {}
    for source in ("I", "II"):
        by_task = [write_gap(features[source, t], *thresholds) for t in (8, 9)]
        gaps[source] = {k: mean(g[k] for g in by_task) for k in ("original_pp", "matched_pp")}
    return dict(
        recovery=table,
        calibration=cal,
        episodes=len(episodes),
        queries=sum(map(len, episodes.values())),
        retention=paired,
        feature_gap_pp=gaps,
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
