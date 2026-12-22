"""Reconstruct both batches without source videos. Keep prompts, labels and raw annotations local."""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import io
import json
import os

import numpy as np

from plan023 import (ARMS, BATCHES, HERE, TASKS, fingerprint, group_info, require, save, validate)


def summarize(rows, tasks):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        for q in row["questions"]:
            require(q["id"] not in seen, f"Duplicate item {q['id']}")
            seen.add(q["id"])
            groups[q["id"].split("/")[0]].append((row, q))
    require(set(groups) == set(tasks), "Missing or unexpected task")
    for name, items in groups.items():
        require({q["id"] for _,q in items} == {f"{name}/{i:05d}" for i in range(len(items))},
                f"Missing or out-of-range ID in {name}")
    stats = {}
    pools = [(name, groups[name]) for name in tasks]
    if sorted(tasks) == TASKS:
        pools.append(("micro", [item for _, items in pools for item in items]))
    for name, items in pools:
        n = len(items)
        score = dict(questions=n, methods={}, full_minus={})
        for arm in ARMS:
            correct = sum(q["reads"][arm]["correct"] for _, q in items)
            count = sum(row["layout"][arm]["tokens"] for row, _ in items)
            score["methods"][arm] = dict(correct=correct, accuracy=100*correct/n, mean_visual_tokens=count/n)
        for arm in ARMS[1:]:
            flips = [int(q["reads"]["full"]["correct"])-int(q["reads"][arm]["correct"]) for _, q in items]
            score["full_minus"][arm] = dict(delta_pp=100*sum(flips)/n, gains=flips.count(1), losses=flips.count(-1))
        stats[name] = score
    if "micro" in stats:
        macro = {a: sum(stats[t]["methods"][a]["accuracy"] for t in TASKS)/len(TASKS) for a in ARMS}
        stats["macro"] = dict(methods={a:dict(accuracy=macro[a]) for a in ARMS},
                              full_minus={a:dict(delta_pp=macro["full"]-macro[a]) for a in ARMS[1:]})
    return stats


def outputs(run):
    return [run.prefix.with_suffix(ext) for ext in (".json", ".npz")]


def archive(run, groups):
    report, packed = outputs(run)
    report.parent.mkdir(exist_ok=True)
    rows, deltas, offsets = [], [], [0]
    for key, qs in groups.items():
        row, points = run.load(key, qs)
        rows.append(row)
        deltas.append(np.diff(np.asarray(points, dtype=np.int64), prepend=0).astype(np.uint32))
        offsets.append(offsets[-1]+len(points))
    stats = summarize(rows, BATCHES[run.batch])
    tmp = packed.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out, deltas=np.concatenate(deltas), offsets=np.array(offsets, dtype=np.int64))
    os.replace(tmp, packed)
    obj = dict(config=run.cfg, batch=run.batch, date=datetime.now(timezone.utc).date().isoformat(),
               roster=fingerprint(group_info(groups)),
               stats=stats, videos=rows, digest=fingerprint(rows))
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf8")
    os.replace(tmp, report)
    return read_archive(run, groups)


def read_archive(run, groups=None):
    report, packed = outputs(run)
    data = json.loads(report.read_text(encoding="utf8"))
    rows = data["videos"]
    require(data["config"] == run.cfg and data["batch"] == run.batch
            and data["digest"] == fingerprint(rows), f"Corrupt batch: {report}")
    roster = {row["key"]: [(q["id"], q["source"]) for q in row["questions"]] for row in rows}
    require(len(roster) == len(rows) and data["roster"] == fingerprint(roster), "Bad roster or duplicate video")
    if groups is not None:
        require(roster == group_info(groups), "Batch does not cover exactly the original annotations")
    with np.load(packed, allow_pickle=False) as z:
        diff, offsets = z["deltas"], z["offsets"]
        require(len(offsets) == len(rows)+1 and offsets[0] == 0 and offsets[-1] == len(diff)
                and np.all(np.diff(offsets) > 0), "Incomplete positions")
        for i, row in enumerate(rows):
            key = row["key"]
            points = np.cumsum(diff[offsets[i]:offsets[i+1]], dtype=np.int64).tolist()
            validate(row, key, points, run.identity, None if groups is None else groups[key])
    require(data["stats"] == summarize(rows, BATCHES[run.batch]), "Invalid task scores")
    return data


def summary_files(run):
    return [HERE/"results"/(run.name+"-summary"+ext) for ext in (".json", ".csv")]


def combine(run, first, second):
    require(first["batch"] == "a" and second["batch"] == "b" and first["config"] == second["config"] == run.cfg,
            "Incompatible batches")
    rows = first["videos"] + second["videos"]
    require(len({r["key"] for r in rows}) == len(rows), "Unexpected video overlap")
    scores = summarize(rows, TASKS)
    path, table = summary_files(run)
    save(path, dict(config=run.cfg, batches=[first["digest"], second["digest"]], videos=len(rows),
                    frames=sum(r["frames"] for r in rows), stats=scores))
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["task", "questions", "method", "accuracy_pct", "correct", "mean_visual_tokens",
                     "full_minus_method_pp", "full_gains", "full_losses"])
    for task, entry in scores.items():
        for arm, item in entry["methods"].items():
            pair = entry["full_minus"].get(arm, {})
            writer.writerow([task, entry.get("questions"), arm, item["accuracy"], item.get("correct"),
                             item.get("mean_visual_tokens"), pair.get("delta_pp"), pair.get("gains"), pair.get("losses")])
    table.write_text(text.getvalue(), encoding="utf-8-sig", newline="")
    print("Seven-task macro", scores["macro"])
    return scores
