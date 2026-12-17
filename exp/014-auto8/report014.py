"""012 measurement boundaries; all headline comparisons use fresh 014 timings."""
from collections import Counter
import csv
import io
import os
from statistics import mean

from plan014 import LABEL, METHODS, NFRAMES, NQUESTIONS, NVIDEOS, OURS, require, save
from verify014 import require_full
from metrics import REPEATS, accuracy_intervals, intervals, latency, scores, timings
from results012 import MEASURES, costs, ratios

FACTOR_NAMES = ("compression", "after_projection", "full_write", "read_after_flush",
                "response_p50", "response_p95", "write_plus_read", "end_to_end")


def stages(rows):
    t = timings(rows)
    qs = [q for row in rows for q in row["questions"]]
    decode = sum(r["decode_s"] for r in rows)
    after = sum(r["kv_s"] for r in rows)
    write, read, wall = t["write_s"], t["read_after_flush_s"], t["cumulative_wall_s"]
    minutes = t["prefix_minutes"]
    # ReKV has no isolated compression stage. KV and compression overlap for all methods.
    t.update(videos=len(rows), questions=len(qs), decode_s=decode,
             devices=dict(Counter(r["gpu_index"] for r in rows)),
             classes=dict(Counter(r["gpu_class"] for r in rows)),
             peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows),
             read_ms=latency([q["response_s"]-q["flush_s"] for q in qs]),
             refresh_ms=latency([q["flush_s"] for q in qs]),
             response_ms=latency([q["response_s"] for q in qs]),
             seconds_per_minute=dict(decode_sample=decode/minutes,
                                     preprocess_vision_project_and_setup=(write-after)/minutes,
                                     after_projection=after/minutes, read_after_refresh=read/minutes,
                                     conversion_and_other=(wall-decode-write-read)/minutes))
    for k in ("visual_tokens", "added", "inputs", "input_tokens", "short_tokens", "mid_tokens", "long_tokens"):
        if k in qs[0]:
            t["mean_"+k] = mean(q[k] for q in qs)
            t["max_"+k] = max(q[k] for q in qs)
    return t


def historical(run, method, actual, pred):
    # Diagnostics only; a missing historical file never causes a baseline rerun.
    ref = run.previous_e["table"]["recent3_e" if method == OURS else method]
    s, t = actual["scores"], actual["timing"]
    old = ref["timing"]
    check = dict(experiment=ref["experiment"], scores_match=s == ref["scores"],
                 default_time_over_auto8=ratios(t, old, NQUESTIONS), prediction_changes=None)
    if "seconds_per_minute" in old:
        check["default_decode_over_auto8"] = (old["seconds_per_minute"]["decode_sample"]
                                             /t["seconds_per_minute"]["decode_sample"])
    if method == OURS:
        known = run.previous_e["predictions_by_id"]
        check["token_means_match"] = all(t["mean_"+k] == v for k, v in run.previous_e["token_means"].items())
    elif method == "fluxmem":
        known = run.flux["predictions_by_id"]
    else:
        previous = run.exp9.previous.old
        try:
            previous.initialize()
            known = {q["id"]:q["prediction"] for i in range(NVIDEOS)
                     for q in previous.read(method, i)["questions"]}
        except (OSError, TypeError, ValueError, KeyError, IndexError):
            return check
    if set(known) == set(pred):
        changes = [qid for qid in pred if pred[qid] != known[qid]]
        check.update(prediction_changes=len(changes), changed_ids=changes)
    return check


def compact(rows):
    fields = ["gpu_index", "gpu_class", "frames", "decode_s", "compression_s", "kv_s", "write_s",
              "wall_s", "peak_bytes", "peak_reserved_bytes", "min_free_mib", "max_outside_mib"]
    columns = fields + ["questions", "refresh_s", "read_s", "delays_ms"]
    values = []
    for row in rows:
        qa = row["questions"]
        values.append([*[row[k] for k in fields], len(qa), sum(q["flush_s"] for q in qa),
                       sum(q["response_s"]-q["flush_s"] for q in qa),
                       [round(q["response_s"]*1000, 4) for q in qa]])
    return dict(video_columns=columns, video_rows=values)


def csv_text(result):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment", "method", "RT_pct", "BT_pct", "RT_BT_pct", *MEASURES, "write_fps",
                     "decode_sample_s_per_video_minute", "refresh_ms_mean", "response_ms_mean",
                     "peak_allocated_GiB", "paired_prefix", *["Ours_speedup_"+k for k in FACTOR_NAMES],
                     "prior_prediction_changes", "prior_end_to_end_over_auto8"])
    for method in METHODS:
        entry = result["table"][method]
        s, t, old = entry["scores"], entry["timing"], entry["history"]
        factors = result["speedups"].get(method, {}).get("ratios", {})
        writer.writerow(["014", LABEL[method], s["RT"], s["BT"], s["RT_BT"], *costs(t, s["questions"]).values(),
                         t["write_fps"], t["seconds_per_minute"]["decode_sample"], t["refresh_ms"]["mean"],
                         t["response_ms"]["mean"], t["peak_allocated_bytes"]/1024**3, True,
                         *[1. if method == OURS else factors.get(k) for k in MEASURES],
                         old["prediction_changes"], old["default_time_over_auto8"].get("seconds_per_video_minute")])
    return buf.getvalue()


def summarize(run):
    checked = require_full(run)
    result = dict(config=run.config, verification=checked, videos=NVIDEOS, questions=NQUESTIONS,
                  bootstrap_repeats=REPEATS, table={}, speedups={})
    table = result["table"]
    records = {}
    for method in METHODS:
        rows = [run.read(method, i) for i in range(NVIDEOS)]
        records[method] = rows
        qa = [q for row in rows for q in row["questions"]]
        predictions = {q["id"]:q["prediction"] for q in qa}
        require(len(qa) == len(predictions) == NQUESTIONS and sum(r["frames"] for r in rows) == NFRAMES,
                f"Incomplete measurements for {method}")
        subset = [rows[i] for i in sorted(run.panel)]
        stats = stages(rows)
        require(len(stats["gpus"]) == 1, f"Mixed GPU types within {method}")
        item = dict(scores=scores(qa), timing=stats, panel=stages(subset), predictions_by_id=predictions,
                    panel_all_idle=all(r["gpu_class"] == "idle" for r in subset), **compact(rows))
        item["history"] = historical(run, method, item, predictions)
        print(LABEL[method], "vs. previous predictions:", item["history"]["prediction_changes"],
              "scores match:", item["history"]["scores_match"], flush=True)
        table[method] = item
    for method in METHODS:
        if method == OURS:
            continue
        ours, other = table[OURS], table[method]
        factors = ratios(ours["timing"], other["timing"], NQUESTIONS)
        require(factors, f"Incomparable timings: {method}, check GPU model and input size")
        ours_panel = [records[OURS][i] for i in sorted(run.panel)]
        other_panel = [records[method][i] for i in sorted(run.panel)]
        result["speedups"][method] = dict(
            ratios=factors, paired_ci95=intervals(records[OURS], records[method]),
            panel_ratios=ratios(ours["panel"], other["panel"], ours["panel"]["questions"]),
            panel_paired_ci95=intervals(ours_panel, other_panel),
            delta_pp={k:ours["scores"][k]-other["scores"][k] for k in ("RT", "BT", "RT_BT")},
            accuracy_ci95_pp=accuracy_intervals(records[OURS], records[method]))
    text = csv_text(result)
    save(run.target, result)
    path = run.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(text, "汇总已保存", run.target, path, flush=True)
    return result
