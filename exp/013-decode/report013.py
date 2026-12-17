"""Aggregate over exactly the same videos and repeats. Never mix failed trials into ratios."""
import csv
import io
import os

import numpy as np

from plan013 import METHODS, ROUNDS, require, save


def pair_times(record, method):
    group = [x for x in record["trials"] if x["method"] == method]
    if not group:
        return "skipped", None
    if any("error" in x for x in group):
        return "error", None
    if any("mismatch" in x for x in group):
        return "mismatch", None
    require(len(group) == ROUNDS, "Missing measurement")
    return "exact", np.array([[x["decode_s"], x["rgb_s"], x["decode_s"] + x["rgb_s"]]
                              for x in sorted(group, key=lambda x: x["repeat"])])


def compare(records, method):
    counts = dict(exact=0, mismatch=0, error=0, skipped=0)
    base, candidate = [], []
    for row in records:
        state, current = pair_times(row, method)
        counts[state] += 1
        if state == "exact":
            base.append(pair_times(row, "default")[1])
            candidate.append(current)
    full = counts["exact"] == len(records)
    result = dict(coverage=counts, eligible=full, speedups=None)
    # A different FFmpeg pixel conversion can leave all timestamps intact. Keep
    # these times strictly diagnostic, even if NVDEC has no byte-exact videos.
    if counts["mismatch"]:
        totals = []
        for row in records:
            trials = [x for x in row["trials"] if x["method"] == method]
            ref = row["reference"]
            if len(trials) != ROUNDS or any("error" in x or x["questions"] != ref["questions"]
                    or [s[:3] for s in x["samples"]] != [s[:3] for s in ref["samples"]] for x in trials):
                continue
            old = pair_times(row, "default")[1].sum(axis=0)
            totals.append([old[0], old[2], sum(x["decode_s"] for x in trials),
                           sum(x["decode_s"]+x["rgb_s"] for x in trials)])
        if len(totals) > counts["exact"]:
            d, s, new_d, new_s = np.sum(totals, axis=0).tolist()
            result["diagnostic_not_rgb_exact"] = dict(videos=len(totals), decode_ratio=d/new_d, input_ratio=s/new_s)
    if not base:
        return result
    a, b = np.asarray(base), np.asarray(candidate)
    # Each video contributes its average duration over the two passes.
    ua, ub = a.mean(axis=1), b.mean(axis=1)
    speed = ua.sum(axis=0) / ub.sum(axis=0)
    names = ("decode_sample", "rgb", "decode_to_rgb")
    compared = dict(baseline_s=dict(zip(names, ua.sum(axis=0).tolist())),
                    measured_s=dict(zip(names, ub.sum(axis=0).tolist())),
                    ratios=dict(zip(names, speed.tolist())),
                    per_pass_input_speedup=(a[:, :, 2].sum(axis=0)/b[:, :, 2].sum(axis=0)).tolist(),
                    input_wins=int((ua[:, 2] > ub[:, 2]).sum()))
    if len(base) > 1:
        idx = np.random.default_rng(42).integers(0, len(base), size=(2000, len(base)))
        draws = ua[idx].sum(axis=1)/ub[idx].sum(axis=1)
        compared["ci95"] = dict(zip(names, np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()))
    result["matched_only"] = compared
    if full:
        result["speedups"] = compared["ratios"]
    return result


def summarize(run):
    runtime = run.runtime().copy()
    if runtime["gpu"]:
        runtime["gpu"] = {k: v for k, v in runtime["gpu"].items() if k != "uuid"}
    records = [run.read(entry) for entry in run.entries]
    stats = {method: compare(records, method) for method in METHODS}
    require(stats["default"]["eligible"], "Invalid reference")
    best = max((m for m in METHODS if stats[m]["eligible"]),
               key=lambda m: stats[m]["speedups"]["decode_to_rgb"])
    examples = []
    for row in records:
        ref = row["reference"]
        compact = [{k: v for k, v in trial.items() if k not in ("samples", "questions")}
                   for trial in row["trials"]]
        examples.append(dict(index=row["entry"]["index"], history=row["history"], info=ref["info"],
                             last_prefix=ref["questions"][-1]["prefix"], trials=compact))
    result = dict(config=run.config, runtime=runtime, videos=len(records),
                  questions=sum(len(r["entry"]["questions"]) for r in records),
                  frames=sum(len(r["reference"]["samples"]) for r in records),
                  minutes=sum(r["entry"]["questions"][-1]["time"] for r in records)/60,
                  verified_012=sum(r["history"] == "all_question_prefixes" for r in records),
                  methods=stats, fastest_exact=best, details=examples)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["method", "videos", "exact", "mismatch", "error", "skipped", "eligible",
                     "decode_sample_s", "rgb_s", "decode_to_rgb_s", "decode_speedup", "rgb_speedup",
                     "input_speedup", "input_ci_low", "input_ci_high", "round1_input_speedup",
                     "round2_input_speedup", "input_wins", "fastest_exact"])
    for name, entry in stats.items():
        if entry.get("diagnostic_not_rgb_exact"):
            print(name, "仅供诊断，像素未完全一致", entry["diagnostic_not_rgb_exact"])
        data = entry.get("matched_only") if entry["eligible"] else None
        values = ([*data["measured_s"].values(), *data["ratios"].values(),
                   *data.get("ci95", {}).get("decode_to_rgb", [None, None]),
                   *data["per_pass_input_speedup"], data["input_wins"]] if data else [None]*11)
        writer.writerow([name, len(records), *entry["coverage"].values(), entry["eligible"], *values, name == best])
    save(run.target, result)
    dest = run.target.with_suffix(".csv")
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
    tmp.replace(dest)
    print(buf.getvalue(), f"Fastest exact input path: {best}. Saved {run.target}", flush=True)
    return result
