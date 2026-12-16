"""Measure E once, check 010 predictions and compare with immutable prior measurements."""
import csv
import io
import json
import math
import os
from statistics import mean

import numpy as np

from plan012 import BASE_METHOD, RESULT11, ovo, require, save
from metrics import (HISTORICAL, LABELS, REPEATS, accuracy_intervals, intervals,
                     read_previous, scores, split_times, timings)

NAMES = dict(LABELS, fluxmem="FluxMem (OneVision port)", recent3_e="Recent-3 E")
MEASURES = ("compression_ms_per_frame", "kv_stage_ms_per_frame", "write_s_per_video_minute",
            "read_ms_mean", "option_ms_p50", "option_ms_p95", "write_plus_read_s_per_video_minute",
            "seconds_per_video_minute")
PREFIX = ("id", "task", "time", "answer", "frames", "last_pts", "prefix")
MEMORY = ("base_positions_sha256", "visual_tokens", "base_tokens", "extra_tokens")


def costs(t, n):
    c = {k: t.get(k) for k in MEASURES}
    c["read_ms_mean"] = t["read_after_flush_s"] * 1000 / n
    c["write_plus_read_s_per_video_minute"] = (t["write_s"] + t["read_after_flush_s"]) / t["prefix_minutes"]
    return c


def ratios(current, old, n):
    if (len(current["gpus"]) != 1 or current["gpus"] != old["gpus"] or current["frames"] != old["frames"]
            or not math.isclose(current["prefix_minutes"], old["prefix_minutes"], abs_tol=1e-6)):
        return {}
    a, b = costs(current, n), costs(old, n)
    return {k: b[k]/a[k] for k in MEASURES if b[k] is not None and a[k]}


def check_inputs(rows, previous, fields):
    require(len(previous) == len(rows), "Missing videos")
    for row, old in zip(rows, previous):
        require(row["video"] == old["video"] and len(row["questions"]) == len(old["questions"]),
                "Historical video or question count differs")
        for a, b in zip(row["questions"], old["questions"]):
            require(all(a[k] == b[k] for k in fields), f"Input mismatch at {a['id']}")


def check_010(run, rows, qa):
    expected = run.shared["predictions_by_id"]
    if run.full:
        require(set(expected) == {a["id"] for a in qa}, "010 question IDs changed")
    changed = [a["id"] for a in qa if a["prediction"] != expected[a["id"]]["E"]]
    check = dict(changed=len(changed), changed_ids=changed, questions=len(qa), paired=False)
    if run.full:
        ref = run.shared["arms"]["E"]
        check["scores_match"] = scores(qa) == ref["scores"]
        check["token_summary_matches"] = (
            max(a["added"] for a in qa) == ref["added_max"] and
            all(math.isclose(mean(a[k] for a in qa), ref[k+"_mean"]) for k in ("added", "inputs")))
    # Full checkpoints contain PTS and positions. On a fresh clone only the
    # tracked summary is available and the ID/prediction check still runs.
    if all(run.exp10.file(i).is_file() for i in range(len(rows))):
        run.exp10.initialize()
        old = [run.exp10.read(BASE_METHOD, i) for i in range(len(rows))]
        check_inputs(rows, old, PREFIX + MEMORY + ("nonempty_frames",))
        for row in old:
            for a in row["questions"]:
                require(a["variants"]["E"]["prediction"] == expected[a["id"]]["E"],
                        "010 local checkpoint differs from committed E predictions")
        check["paired"] = True
    print("010 E 逐题核对", check, flush=True)
    if changed or not check.get("scores_match", True) or not check.get("token_summary_matches", True):
        print("警告：012 与 010 E 存在差异，请检查 reference_010。汇总保留本轮实际测量值。")
    return check


def prior_rows(run, rows, method):
    if method in HISTORICAL:
        return read_previous(run.exp9, rows, method)
    if method == "recent3_d":
        run.exp9.initialize()
        old = [run.exp9.read(BASE_METHOD, i) for i in range(len(rows))]
        check_inputs(rows, old, PREFIX + MEMORY)
    else:
        # No FluxMem code or weights are imported for this read-only comparison.
        root = ovo.ASSETS / "runs" / "011" / RESULT11.stem
        config = json.loads((root / "config.json").read_text(encoding="utf8"))
        require(config == run.flux["config"], "FluxMem config mismatch")
        identity = ovo.digest(json.dumps(config, sort_keys=True).encode())
        old = []
        for i in range(len(rows)):
            r = json.loads((root / "fluxmem" / f"video-{i:04d}.json").read_text(encoding="utf8"))
            require(r["run"] == identity and r["method"] == method, "FluxMem run mismatch")
            old.append(r)
        check_inputs(rows, old, PREFIX)
    return old


def compare(run, rows, result):
    table = result["table"]
    for method in (*HISTORICAL, "recent3_d"):
        table[method] = run.ref9["table"][method]
    table["fluxmem"] = dict(experiment="011", scores=run.flux["scores"], timing=run.flux["timing"])
    current = result["timing"]
    n = result["scores"]["questions"]
    panel = [rows[i] for i in sorted(run.panel)]
    for method, ref in table.items():
        old = ref["timing"]
        require(n == ref["scores"]["questions"], "Historical question count differs")
        record = dict(ratios=ratios(current, old, n), paired=False,
                      delta_pp={k: result["scores"][k]-ref["scores"][k] for k in ("RT", "BT", "RT_BT")})
        result["historical_speedups"][method] = record
        try:
            records = prior_rows(run, rows, method)
        except FileNotFoundError:
            print(f"{method}: 无完整历史明细，仅使用已提交的独立汇总")
            continue
        require(scores([q for r in records for q in r["questions"]]) == ref["scores"]
                and costs(timings(records), n) == costs(old, n), f"Historical measurements differ: {method}")
        record.update(paired=True, accuracy_ci95_pp=accuracy_intervals(rows, records))
        if record["ratios"]:
            record["paired_ci95"] = intervals(rows, records)
            subset = [records[i] for i in sorted(run.panel)]
            record["panel_ratios"] = ratios(result["subsets"]["panel"], timings(subset),
                                              result["subsets"]["panel"]["questions"])
            record["panel_paired_ci95"] = intervals(panel, subset)


def write_csv(run, result):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment", "method", "RT_pct", "BT_pct", "RT_BT_pct", *MEASURES,
                     "write_fps", "peak_allocated_GiB", "paired_prefix",
                     "E_speedup_compression", "E_speedup_after_projection", "E_speedup_full_write",
                     "E_speedup_read_after_flush", "E_speedup_response_p50", "E_speedup_response_p95",
                     "E_speedup_write_plus_read", "E_speedup_end_to_end"])
    for method, entry in result["table"].items():
        s, t = entry["scores"], entry["timing"]
        check = result["historical_speedups"].get(method, {})
        values = [s["RT"], s["BT"], s["RT_BT"], *costs(t, s["questions"]).values(),
                  t["write_fps"], t["peak_allocated_bytes"]/1024**3]
        factors = [check.get("ratios", {}).get(k) for k in MEASURES]
        if method == "recent3_e":
            factors = [1.0]*len(MEASURES)
        writer.writerow([entry["experiment"], NAMES[method], *values, check.get("paired"), *factors])
    path = run.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(buf.getvalue(), "汇总已保存", run.target, path, flush=True)


def summarize(run):
    rows = [run.read(BASE_METHOD, i) for i in range(len(run.videos))]
    qa = [a for row in rows for a in row["questions"]]
    check = check_010(run, rows, qa)
    panel = [rows[i] for i in sorted(run.panel)]
    groups = {"panel": panel}
    for key in ("gpu_class", "gpu_index"):
        for value in sorted({r[key] for r in rows}):
            groups[f"{key}_{value}"] = [r for r in rows if r[key] == value]
    result = dict(config=run.config, videos=len(rows), scores=scores(qa), timing=split_times(rows),
                  reference_010=check, predictions_by_id={a["id"]: a["prediction"] for a in qa},
                  bootstrap_repeats=REPEATS, panel_all_idle=bool(panel) and all(r["gpu_class"]=="idle" for r in panel),
                  token_means={k: mean(q[k] for q in qa) for k in ("visual_tokens", "added", "inputs", "input_tokens")},
                  added_max=max(q["added"] for q in qa), max_input_tokens=max(q["input_tokens"] for q in qa),
                  subsets={k: split_times(v) for k, v in groups.items() if v},
                  timing_ci95=intervals(rows), panel_ci95=intervals(panel), table={}, historical_speedups={})
    if run.full:
        require(len(rows) == 512 and len(qa) == len(result["predictions_by_id"]) == 1468
                and result["scores"]["RT_BT"] is not None, "Incomplete E roster")
        for ref in (run.ref9, run.flux):
            col = ref["video_columns"].index("frames")
            require([v[col] for v in ref["video_rows"]] == [r["frames"] for r in rows],
                    "Historical per-video sample counts differ")
        compare(run, rows, result)
    result["table"]["recent3_e"] = dict(experiment="012", scores=result["scores"], timing=result["timing"])
    fields = ["gpu_index", "gpu_class", "frames", "decode_s", "compression_s", "write_s", "wall_s",
              "peak_bytes", "peak_reserved_bytes", "min_free_mib", "max_outside_mib"]
    result["video_columns"] = fields + ["questions", "refresh_s", "read_s", "delays_ms", "visual_tokens", "added"]
    result["video_rows"] = [[*[r[k] for k in fields], len(r["questions"]),
                             sum(q["flush_s"] for q in r["questions"]),
                             sum(q["response_s"]-q["flush_s"] for q in r["questions"]),
                             [round(q["response_s"]*1000, 4) for q in r["questions"]],
                             [q["visual_tokens"] for q in r["questions"]],
                             [q["added"] for q in r["questions"]]] for r in rows]
    save(run.target, result)
    write_csv(run, result)
    return result
