"""Separate E/D, F/D and G/D comparisons, with no baseline inference."""
from collections import Counter
import json

import numpy as np

from design import ARMS, BASE_METHOD, ovo, require, save
from report import scores
from summary import bootstrap, diagnostics, metric_values

READOUTS = tuple(ARMS)


def reference(run, rows):
    # The server may have pruned its per-video files. 008 D is a valid fallback
    # only if the 009 manifest attests to identical predictions and paired inputs.
    options = [("009", run.old)]
    check = run.reference["reference_008"]
    if check["paired"] and check["prediction_changes"] == 0:
        options.append(("008 D", run.old.previous))
    fields = ("id", "answer", "task", "time", "frames", "prefix", "last_pts",
              "base_positions_sha256", "visual_tokens", "base_tokens", "extra_tokens")
    for name, old in options:
        try:
            old.initialize()
            result = []
            for i, row in enumerate(rows):
                prior = old.read(BASE_METHOD, i)
                for a, b in zip(row["questions"], prior["questions"]):
                    require(all(a[k] == b[k] for k in fields), f"Prefix or D memory mismatch: {a['id']}")
                result.append(prior["questions"])
            if run.full:
                require(scores([q for group in result for q in group]) == run.reference["scores"],
                        "D scores disagree with the 009 summary")
            return result, name
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            print(f"{name} 逐题配对不可用", exc)
    return None, "summary only"


def compare(stats, groups, full):
    if "D" not in stats:
        return {}
    baseline = metric_values(stats["D"]["scores"])
    paired = "D" in groups
    ci = {}
    if full and paired:
        # 008's four columns are A/B/C/D. Put E/F/G in the first three,
        # keeping D in the last column. Same RT/BT strata and draws for every arm.
        columns = dict(zip("ABCD", [groups[k] for k in (*READOUTS, "D")]))
        ci = bootstrap(columns, repeats=2000)
    contrasts = {}
    for j, arm in enumerate(READOUTS):
        values = metric_values(stats[arm]["scores"])
        delta = {k: v - baseline[k] for k, v in values.items() if v is not None}
        result = dict(delta_pp=delta, paired=paired)
        if paired:
            pairs = [(x, y) for old, new in zip(groups["D"], groups[arm]) for x, y in zip(old, new)]
            result["flips"] = {}
            for label in ("all", "other_than_HLD", *ovo.EXPECTED):
                chosen = [(x["answer"] == x["prediction"], y["answer"] == y["prediction"])
                          for x, y in pairs if label == "all" or x["task"] == label
                          or (label == "other_than_HLD" and x["task"] != "HLD")]
                tally = Counter(chosen)
                result["flips"][label] = dict(gained=tally[False, True], lost=tally[True, False],
                                               both_correct=tally[True, True], both_wrong=tally[False, False])
        if ci:
            result["ci95_pp"] = {k: np.percentile(v[:, j] - v[:, 3], [2.5, 97.5]).tolist()
                                 for k, v in ci.items()}
            x = ci["RT_BT"]
            tail = 2.5/len(ARMS)
            result["rt_bt_bonferroni_ci_pp"] = np.percentile(x[:, j]-x[:, 3], [tail, 100-tail]).tolist()
        contrasts[arm+"-D"] = result
    return contrasts


def summarize(run):
    rows = [run.read(BASE_METHOD, i) for i in range(len(run.videos))]
    old, status = reference(run, rows)
    stats, groups = {}, {}
    if old is not None:
        groups["D"] = old
        base = [q for video in old for q in video]
        stats["D"] = dict(scores=scores(base), **diagnostics(base))
    elif run.full:
        s = run.reference["scores"]
        hits = round(ovo.EXPECTED["HLD"]*s["tasks_pct"]["HLD"]/100)
        stats["D"] = dict(scores=s, hld_correct=hits, other_correct=round(s["questions"]*s["micro_pct"]/100)-hits)
    for arm in ARMS:
        groups[arm] = [[dict(q, **q["variants"][arm]) for q in r["questions"]] for r in rows]
        qa = [q for part in groups[arm] for q in part]
        delays = [q["read_s"]*1000 for q in qa]
        stats[arm] = dict(scores=scores(qa), **diagnostics(qa), added_mean=float(np.mean([q["added"] for q in qa])),
                          added_max=max(q["added"] for q in qa), inputs_mean=float(np.mean([q["inputs"] for q in qa])),
                          read_ms_mean=float(np.mean(delays)), read_ms_p95=float(np.percentile(delays, 95)))
    contrasts = compare(stats, groups, run.full)
    for label, entry in stats.items():
        print(label, metric_values(entry["scores"]), "non-HLD hits", entry["other_correct"])
    for label, entry in contrasts.items():
        print(label, "RT_BT pp", entry["delta_pp"].get("RT_BT"), "ASI pp", entry["delta_pp"].get("ASI"),
              "adjusted CI", entry.get("rt_bt_bonferroni_ci_pp"))
    qa = [q for row in rows for q in row["questions"]]
    windows = sum(row["complete_windows"] for row in rows)
    frames = sum(row["frames"] for row in rows)
    changed = sum(row["changed_extras"] for row in rows)
    launches = []
    for f in sorted(run.root.glob("launch-*.json")):
        record = json.loads(f.read_text(encoding="utf8"))
        # Keep raw UUIDs and driver details in the server logs only.
        for snap in record["snapshots"]:
            for gpu in snap.values():
                gpu.pop("uuid", None)
        for worker in record["workers"]:
            if worker.get("admission"):
                worker["admission"].pop("uuid", None)
        launches.append(record)
    result = dict(config=run.config, videos=len(rows), baseline_source=status, arms=stats, comparisons=contrasts,
                  bootstrap_replicates=2000 if run.full and old is not None else 0,
                  shared_run=dict(frames=frames, forwards=sum(row["forwards"] for row in rows),
                                  worker_s=sum(row["wall_s"] for row in rows),
                                  workers=dict(Counter(row["worker"] for row in rows)),
                                  peak_bytes=max(r["peak_bytes"] for r in rows),
                                  peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows)),
                  gradient=dict(complete_windows=windows, changes=changed,
                                extra_replacement_fraction=changed/(windows*32) if windows else None,
                                questions_with_changes=sum(q["changed_visual"] > 0 for q in qa),
                                mean_changed_positions=float(np.mean([q["changed_visual"] for q in qa])),
                                image_ms_per_frame=1000*sum(row["pixel_s"] for row in rows)/frames,
                                selection_ms_per_frame=1000*sum(row["gradient_selection_s"] for row in rows)/frames),
                  launches=launches)
    # Compact per-item predictions enable downstream paired checks without copying videos or logits.
    result["predictions_by_id"] = {
        q["id"]: {k: predictions[i][j]["prediction"] for k, predictions in groups.items()}
        for i, row in enumerate(rows) for j, q in enumerate(row["questions"])}
    save(run.target, result)
    print("汇总已保存", run.target, "D source", status)
    return result
