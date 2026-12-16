"""Single-policy timings. 007 historical comparisons never launch the other models."""
from collections import Counter
import csv
import io
import json
import os

import numpy as np

from timing_run import BASE_METHOD, ovo, require, save
from report import scores, timings
from study import choice
from summary import bootstrap

HISTORICAL = ("rekv", "hermes", "mukv", "ours", "ours_recent3")
LABELS = dict(rekv="ReKV", hermes="HERMES", mukv="MuKV", ours="Ours",
              ours_recent3="Recent-3 A", recent3_d="Recent-3 D")
RATIO_METRICS = ("compression_ms_per_frame", "kv_stage_ms_per_frame", "write_s_per_video_minute",
                 "seconds_per_video_minute")
REPEATS = 2000


def latency(seconds):
    ms = np.asarray(seconds) * 1000
    return dict(mean=float(ms.mean()), p50=float(np.median(ms)), p95=float(np.percentile(ms, 95)))


def split_times(rows):
    """Disjoint components. Flush is a subset of write, not an additional term."""
    t = timings(rows)
    q = [a for row in rows for a in row["questions"]]
    decode = sum(row["decode_s"] for row in rows)
    write, read, wall = t["write_s"], t["read_after_flush_s"], t["cumulative_wall_s"]
    minutes = t["prefix_minutes"]
    t.update(videos=len(rows), questions=len(q), questions_per_video_minute=len(q)/minutes,
             devices=dict(Counter(r["gpu_index"] for r in rows)),
             classes=dict(Counter(r["gpu_class"] for r in rows)),
             peak_reserved_bytes=max(row["peak_reserved_bytes"] for row in rows),
             mean_visual_tokens=float(np.mean([a["visual_tokens"] for a in q])),
             max_visual_tokens=max(a["visual_tokens"] for a in q),
             read_ms=latency([a["response_s"]-a["flush_s"] for a in q]),
             refresh_ms=latency([a["flush_s"] for a in q]),
             response_ms=latency([a["response_s"] for a in q]),
             seconds_per_minute=dict(decode_sample=decode/minutes,
                                     preprocess_vision_project_and_setup=(write-t["compression_s"])/minutes,
                                     compression_and_memory=t["compression_s"]/minutes,
                                     read_after_refresh=read/minutes,
                                     conversion_and_other=(wall-decode-write-read)/minutes))
    return t


def intervals(rows, ref=None):
    """Ratios of totals over paired video draws. Does not estimate run-to-run variance."""
    def columns(records):
        return np.array([[r["questions"][-1]["time"]/60, r["frames"], r["wall_s"], r["write_s"],
                          r["kv_s"], r["compression_s"] or 0.] for r in records], dtype=float)

    def values(t):
        mins, frames, wall, write, kv, comp = t.T
        return dict(seconds_per_video_minute=wall/mins, write_s_per_video_minute=write/mins,
                    kv_stage_ms_per_frame=kv*1000/frames, compression_ms_per_frame=comp*1000/frames,
                    write_fps=frames/write)

    if len(rows) < 2:
        return {}
    indices = np.random.default_rng(42).integers(len(rows), size=(REPEATS, len(rows)))
    sample = values(columns(rows)[indices].sum(axis=1))
    if ref is not None:
        other = values(columns(ref)[indices].sum(axis=1))
        sample = {k: other[k]/sample[k] for k in RATIO_METRICS
                  if k != "compression_ms_per_frame" or ref[0]["compression_s"] is not None}
    return {key: np.percentile(series, [2.5, 97.5]).tolist() for key, series in sample.items()}


def read_previous(run, rows, method=None):
    """Require all records in the same order. Never select only the easy-to-match pairs."""
    previous = run.previous if method is None else run.previous.old
    previous.initialize()
    result = []
    for i, row in enumerate(rows):
        ref = previous.read(method or BASE_METHOD, i)
        for a, b in zip(row["questions"], ref["questions"]):
            keys = ["id", "answer", "task", "time", "last_pts", "frames", "prefix"]
            if method is None or method == BASE_METHOD:
                keys.extend(["base_positions_sha256", "visual_tokens", "extra_tokens"])
            require(all(a[k] == b[k] for k in keys), f"prefix mismatch at question {a['id']}")
        result.append(ref)
    if run.full:
        source = (run.results8["arms"]["D"] if method is None
                  else run.previous.reference["methods"][method])
        require(scores([q for r in result for q in r["questions"]]) == source["scores"],
                "Stored previous predictions disagree with published summary")
    return result


def compare_008(run, rows, actual):
    reference = run.results8["arms"]["D"]["scores"]
    result = {}
    if run.full:
        result["summary_matches"] = actual == reference
        result["rt_bt_delta_pp"] = actual["RT_BT"] - reference["RT_BT"]
        result["same_frame_total"] = sum(r["frames"] for r in rows) == run.results8["shared_run"]["frames"]
    hld = {q["id"]: q for q in run.results8["hld_details"]}
    qa = [q for row in rows for q in row["questions"]]
    result["hld_prediction_changes"] = sum(
        q["prediction"] != choice("ABCDE"[:len(hld[q["id"]]["D"])], hld[q["id"]]["D"])
        for q in qa if q["task"] == "HLD")
    try:
        old = read_previous(run, rows)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print("008 逐题核验不可用", error)
        result["paired"] = False
        result["reason"] = type(error).__name__
        return result
    result["paired"] = True
    changed = [a["id"] for row, ref in zip(rows, old) for a, b in zip(row["questions"], ref["questions"])
               if a["prediction"] != b["readouts"]["D"]["prediction"]]
    result.update(prediction_changes=len(changed), changed_question_ids=changed)
    return result


def speedups(current, old):
    if len(current["gpus"]) != 1 or current["gpus"] != old["gpus"]:
        return {}
    return {metric: old[metric]/current[metric] for metric in RATIO_METRICS if old[metric] is not None}


def accuracy_intervals(rows, ref):
    # Reuse 008's RT/BT video strata. Place the matched historical method in
    # column A and this independent run in D, without re-evaluating either.
    draws = bootstrap({"A": [r["questions"] for r in ref], "D": [r["questions"] for r in rows]}, REPEATS)
    return {m: np.percentile(draws[m][:, 3] - draws[m][:, 0], [2.5, 97.5]).tolist()
            for m in ("HLD", "RT", "BT", "RT_BT")}


def csv_path(run):
    return run.target.with_suffix(".csv")


def write_table(run, result):
    columns = ["experiment", "method", "RT_pct", "BT_pct", "RT_BT_pct", "HLD_pct",
               "compression_ms_per_frame", "kv_stage_ms_per_frame", "write_fps",
               "write_s_per_video_minute", "read_after_flush_ms_mean", "option_ms_p50",
               "option_ms_p95", "seconds_per_video_minute", "peak_allocated_GiB",
               "D_minus_method_RT_BT_pp", "paired_ci95_low_pp", "paired_ci95_high_pp",
               "D_speedup_compression", "D_speedup_after_projection", "D_speedup_writing", "D_speedup_end_to_end"]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for k, row in result["table"].items():
        s, t = row["scores"], row["timing"]
        vals = [s["RT"], s["BT"], s["RT_BT"], s["tasks_pct"].get("HLD"),
                t["compression_ms_per_frame"], t["kv_stage_ms_per_frame"], t["write_fps"],
                t["write_s_per_video_minute"], t["read_after_flush_s"] * 1000/s["questions"],
                t["option_ms_p50"], t["option_ms_p95"], t["seconds_per_video_minute"],
                t["peak_allocated_bytes"]/1024**3]
        comparison = result["historical_speedups"].get(k, {})
        vals.append(comparison.get("delta_pp", {}).get("RT_BT"))
        vals.extend(comparison.get("accuracy_ci95_pp", {}).get("RT_BT", [None, None]))
        vals.extend(comparison.get("ratios", {}).get(m) for m in RATIO_METRICS)
        writer.writerow([row["experiment"], LABELS[k], *["" if x is None else f"{x:.5f}" for x in vals]])
    path = csv_path(run)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
    os.replace(tmp, path)
    print(buf.getvalue(), flush=True)


def summarize(run):
    rows = [run.read(BASE_METHOD, i) for i in range(len(run.videos))]
    actual = scores([a for row in rows for a in row["questions"]])
    timing = split_times(rows)
    check = compare_008(run, rows, actual)
    print("008 D 复核", check.get("summary_matches"), "逐题配对", check["paired"],
          "预测变化", check.get("prediction_changes"), flush=True)
    if (check.get("summary_matches") is False or check.get("same_frame_total") is False
            or check.get("prediction_changes", 0) or check["hld_prediction_changes"]):
        print("警告：与 008 D 的结果存在差异。表格使用 009 实测值，请核查 reference_008。")
    panel = [rows[i] for i in sorted(run.panel)]
    groups = {"panel": panel}
    for key in ("gpu_class", "gpu_index"):
        for name in sorted({r[key] for r in rows}):
            groups[f"{key}_{name}"] = [r for r in rows if r[key] == name]
    subsets = {k: split_times(v) for k, v in groups.items() if v}
    result = dict(config=run.config, videos=len(rows), scores=actual, timing=timing,
                  reference_008=check, subsets=subsets, bootstrap_repeats=REPEATS,
                  panel_all_idle=bool(panel) and all(r["gpu_class"] == "idle" for r in panel),
                  timing_ci95=intervals(rows), panel_ci95=intervals(panel),
                  table={}, historical_speedups={})
    if run.full:
        for method in HISTORICAL:
            ref = run.previous.reference["methods"][method]
            old = ref["timing"]
            result["table"][method] = dict(experiment="007", scores=ref["scores"], timing=old)
            same = (old["frames"] == timing["frames"] and
                    abs(old["prefix_minutes"] - timing["prefix_minutes"]) < 1e-6)
            ratios = speedups(timing, old) if same else {}
            delta = {k: actual[k] - ref["scores"][k] for k in ("RT", "BT", "RT_BT")}
            delta["HLD"] = actual["tasks_pct"]["HLD"] - ref["scores"]["tasks_pct"]["HLD"]
            comparison = dict(ratios=ratios, delta_pp=delta, same_totals=same, paired=False)
            result["historical_speedups"][method] = comparison
            try:
                records = read_previous(run, rows, method)
                check_times = timings(records)
                require(all(check_times[m] == old[m] for m in RATIO_METRICS), "007 timing mismatch")
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                print(f"007 {method} 仅使用历史汇总，逐视频配对不可用", error)
                continue
            comparison.update(paired=True, accuracy_ci95_pp=accuracy_intervals(rows, records))
            if not ratios:
                continue
            comparison["paired_ci95"] = intervals(rows, records)
            if panel:
                old_panel = [records[i] for i in sorted(run.panel)]
                panel_times = timings(old_panel)
                comparison["panel_ratios"] = speedups(subsets["panel"], panel_times)
                comparison["panel_paired_ci95"] = intervals(panel, old_panel)
    result["table"]["recent3_d"] = dict(experiment="009", scores=actual, timing=timing)
    # Row i corresponds to config.videos[i]. Keep per-video data for later paired analyses.
    fields = ["gpu_index", "gpu_class", "frames", "decode_s", "compression_s", "write_s",
              "wall_s", "peak_bytes", "peak_reserved_bytes", "min_free_mib", "max_outside_mib"]
    result["video_columns"] = fields + ["questions", "refresh_s", "read_s", "delays_ms"]
    result["video_rows"] = [[*[r[k] for k in fields], len(r["questions"]),
                            sum(q["flush_s"] for q in r["questions"]),
                            sum(q["response_s"]-q["flush_s"] for q in r["questions"]),
                            [round(q["response_s"] * 1000, 4) for q in r["questions"]]] for r in rows]
    save(run.target, result)
    write_table(run, result)
    print("汇总已保存", run.target, csv_path(run), "固定子集全部通过空闲卡检查", result["panel_all_idle"])
    return result
