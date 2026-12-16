"""Read-only comparisons. Only 011 writes new per-video measurements."""
import csv
import io
import json
import os
from statistics import mean

from plan011 import LABEL, METHOD, RESULT10, ovo, require, save, study
from metrics import LABELS, accuracy_intervals, intervals, scores, speedups, split_times


def compare(run, rows, result):
    old = run.reference
    prior = old["timing"]
    timing = result["timing"]
    ref = json.loads(RESULT10.read_text(encoding="utf8"))
    require(ref["config"]["videos"] == run.videos and ref["arms"]["D"]["scores"] == old["scores"]
            and ref["config"]["annotation_sha256"] == ovo.ANNOTATION and ref["config"]["fps"] == run.fps,
            "Incompatible historical scores")
    for m in ("rekv", "hermes", "mukv", "recent3_d"):
        result["table"][LABELS[m]] = old["table"][m]
    result["table"]["Recent-3 E"] = dict(experiment="010", scores=ref["arms"]["E"]["scores"], timing=None)
    counts = [v[old["video_columns"].index("frames")] for v in old["video_rows"]]
    require(counts == [r["frames"] for r in rows] and timing["frames"] == prior["frames"]
            and abs(timing["prefix_minutes"] - prior["prefix_minutes"]) < 1e-6,
            "Sampling differs from 009. Inspect per-video checkpoints before reporting.")
    check = dict(same_frame_counts=True, pts_verified=False)
    result["reference_009"] = check
    if all(run.prior.file(i).is_file() for i in range(len(rows))):
        run.prior.initialize()
        previous = [run.prior.read(study.BASE_METHOD, i) for i in range(len(rows))]
        for row, record in zip(rows, previous):
            for q, d in zip(row["questions"], record["questions"]):
                require(all(q[k] == d[k] for k in ("id", "task", "answer", "time", "last_pts", "frames", "prefix")),
                        f"009 PTS prefix mismatch: {q['id']}")
        require(scores([a for r in previous for a in r["questions"]]) == old["scores"], "009 predictions changed")
        check.update(pts_verified=True, fluxmem_minus_D_ci95_pp=accuracy_intervals(rows, previous))
        if speedups(timing, prior):
            check["D_time_over_fluxmem_ci95"] = intervals(rows, previous)
    else:
        print("009 checkpoints absent or incomplete. Frame counts checked, no PTS pairing or paired intervals.")
    result["historical"] = {}
    for label, record in result["table"].items():
        delta = {k: result["scores"][k]-record["scores"][k] for k in ("RT", "BT", "RT_BT")}
        costs = record["timing"]
        ratios = speedups(timing, costs) if costs and costs["frames"] == timing["frames"] else {}
        result["historical"][label] = dict(fluxmem_minus_method_pp=delta, method_time_over_fluxmem=ratios)


def csv_report(result):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    tasks = list(ovo.EXPECTED)
    writer.writerow(["experiment", "method", "RT_pct", "BT_pct", "RT_BT_pct", "micro_pct",
                     *[t+"_pct" for t in tasks], "compression_ms_per_frame", "kv_stage_ms_per_frame",
                     "write_fps", "write_s_per_video_minute", "read_after_flush_ms_mean", "option_ms_p50",
                     "option_ms_p95", "seconds_per_video_minute", "peak_allocated_GiB"])
    for label, record in result["table"].items():
        s, t = record["scores"], record["timing"]
        values = [s["RT"], s["BT"], s["RT_BT"], s["micro_pct"], *[s["tasks_pct"].get(k) for k in tasks]]
        if t:
            values += [t["compression_ms_per_frame"], t["kv_stage_ms_per_frame"], t["write_fps"],
                       t["write_s_per_video_minute"], 1000*t["read_after_flush_s"]/s["questions"],
                       t["option_ms_p50"], t["option_ms_p95"], t["seconds_per_video_minute"],
                       t["peak_allocated_bytes"]/1024**3]
        else:
            values += [None]*9
        writer.writerow([record["experiment"], label, *["" if x is None else f"{x:.5f}" for x in values]])
    return buf.getvalue()


def summarize(run):
    rows = [run.read(METHOD, i) for i in range(len(run.videos))]
    questions = [q for row in rows for q in row["questions"]]
    actual, timing = scores(questions), split_times(rows)
    sample = [rows[i] for i in sorted(run.panel)]
    groups = {"panel": sample}
    for key in ("gpu_class", "gpu_index"):
        for value in sorted({r[key] for r in rows}):
            groups[f"{key}_{value}"] = [r for r in rows if r[key] == value]
    result = dict(config=run.config, videos=len(rows), scores=actual, timing=timing,
                  subsets={k: split_times(v) for k, v in groups.items() if v},
                  panel_all_idle=bool(sample) and all(r["gpu_class"] == "idle" for r in sample),
                  token_means={k: mean(q[k] for q in questions)
                               for k in ("short_tokens", "mid_tokens", "long_tokens", "visual_tokens", "input_tokens")},
                  max_input_tokens=max(q["input_tokens"] for q in questions),
                  timing_ci95=intervals(rows), predictions_by_id={q["id"]: q["prediction"] for q in questions},
                  table={})
    if run.full:
        require(len(questions) == len(result["predictions_by_id"]) == 1468 and len(rows) == 512
                and actual["RT_BT"] is not None, "Incomplete roster")
        compare(run, rows, result)
    result["table"][LABEL] = dict(experiment="011", scores=actual, timing=timing)
    fields = ["gpu_index", "gpu_class", "frames", "decode_s", "compression_s", "write_s", "wall_s",
              "peak_bytes", "peak_reserved_bytes", "min_free_mib", "max_outside_mib"]
    result["video_columns"] = fields + ["questions", "refresh_s", "read_s", "delays_ms", "visual_tokens"]
    result["video_rows"] = [[*[r[k] for k in fields], len(r["questions"]),
                             sum(q["flush_s"] for q in r["questions"]),
                             sum(q["response_s"]-q["flush_s"] for q in r["questions"]),
                             [round(q["response_s"]*1000, 4) for q in r["questions"]],
                             [q["visual_tokens"] for q in r["questions"]]] for r in rows]
    table = csv_report(result)
    save(run.target, result)
    path = run.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(table, encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(table, "汇总已保存", run.target, path, flush=True)
    return result
