"""Video-cluster paired bootstrap, including unequal questions per cluster."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data import ROOT
from evaluate import save
from selection import ANCHORS, BUDGET, GROUPS

PAIRS = (("S", "A"), ("T0", "A"), ("Tm", "A"), ("Tm", "T0"),
         ("S", "S-shuffle"), ("T0", "T0-shuffle"), ("Tm", "Tm-shuffle"))


def summarize(clusters):
    counts = np.array([len(rows) for rows in clusters.values()])
    hits = np.array([[sum(q["predictions"][g] == q["answer"] for q in rows)
                      for g in GROUPS] for rows in clusters.values()])
    accuracy = hits.sum(axis=0) / counts.sum()
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1/len(counts)), size=2000)
    means = (weights @ hits) / (weights @ counts)[:, None]
    contrasts = {}
    for treatment, control in PAIRS:
        a, b = GROUPS.index(treatment), GROUPS.index(control)
        ci = np.percentile(100*(means[:, a]-means[:, b]), [2.5, 97.5]).tolist()
        contrasts[f"{treatment}-{control}"] = dict(
            delta_pp=100*(accuracy[a]-accuracy[b]), ci95_pp=ci if len(counts)>1 else None)
    return dict(videos=len(counts), questions=int(counts.sum()),
                accuracy_pct=dict(zip(GROUPS, (100*accuracy).tolist())), paired=contrasts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cfg = json.loads((args.output / "config.json").read_text())
    groups = defaultdict(lambda: defaultdict(list))
    supports, costs = Counter(), Counter()
    slots = seconds = peak = prefix_seconds = 0
    for i, video in enumerate(cfg["videos"]):
        # An incomplete run cannot be reported as complete.
        rec = json.loads((args.output / f"video-{i:05d}.json").read_text())
        if rec["video"] != video:
            raise ValueError(f"Wrong record for {video}")
        seconds += rec["wall_seconds"]
        prefix_seconds += rec["prefix_seconds"]
        peak = max(peak, rec["peak_cuda_bytes"])
        costs.update(rec["selector_seconds"])
        for q in rec["questions"]:
            groups["all"][video].append(q)
            groups["task/" + q["task"]][video].append(q)
            groups["frames/" + q["frames"]][video].append(q)
            slots += q["n_windows"] * (BUDGET-ANCHORS)
            supports.update(q["supports"])
    protocol = dict(cfg)
    protocol.pop("videos")
    summary = dict(protocol=protocol, scores={k: summarize(v) for k, v in groups.items()},
                   support_fraction={g: supports[g]/slots for g in ("S", "T0", "Tm")},
                   cumulative_worker_seconds=seconds, max_cuda_allocated_bytes=peak,
                   worker_seconds_per_video_minute=seconds*60/prefix_seconds if prefix_seconds else None,
                   selector_seconds=dict(costs))
    target = ROOT / "exp/001-anchor-context/results" / (args.output.name + ".json")
    target.parent.mkdir(exist_ok=True)
    save(target, summary)
    print(json.dumps(summary["scores"]["all"], indent=2))
    print(target)


if __name__ == "__main__":
    main()
