"""Paired accuracy and independent stage costs at a fixed 64 positions per window."""
import csv
import io
import os

import numpy as np

from plan015 import BUDGET, NQUESTIONS, NVIDEOS, OURS, REFERENCE, TRIALS, ovo, require, save
from report014 import compact, stages
from results012 import ratios
from metrics import REPEATS, intervals, scores
from summary import bootstrap


def compare(groups, arms):
    # Same video resamples in all three columns, stratified by RT and BT.
    columns = {letter:[r["questions"] for r in groups[n]]
               for n,letter in zip((*TRIALS, REFERENCE), "ABD")}
    draws = bootstrap(columns, REPEATS)
    old = arms[REFERENCE]
    for j, n in enumerate(TRIALS):
        arm = arms[n]
        differences = {key:v[:,j]-v[:,3] for key,v in draws.items()}
        arm["ci95_pp"] = {k:np.percentile(v,[2.5, 97.5]).tolist() for k,v in differences.items()}
        arm["adjusted_rt_bt_ci_pp"] = np.percentile(differences["RT_BT"],[1.25, 98.75]).tolist()
        arm["delta_pp"] = {k:arm["scores"][k]-old["scores"][k] for k in ("RT", "BT", "RT_BT", "micro_pct")}
        flips = {k:dict(gained=0,lost=0) for k in (*ovo.EXPECTED, "all")}
        for key in ovo.EXPECTED:
            arm["delta_pp"][key] = arm["scores"]["tasks_pct"][key]-old["scores"]["tasks_pct"][key]
        changed = 0
        for before,after in zip(groups[REFERENCE], groups[n], strict=True):
            for a,b in zip(before["questions"], after["questions"], strict=True):
                require(a["id"] == b["id"] and a["answer"] == b["answer"], "Question pair mismatch")
                changed += a["base_positions_sha256"] != b["base_positions_sha256"]
                left, right = a["prediction"] == a["answer"], b["prediction"] == b["answer"]
                if left != right:
                    for key in ("all", b["task"]):
                        flips[key]["gained" if right else "lost"] += 1
        arm.update(flips=flips, changed_position_hashes=changed,
                   baseline_time_over_arm=ratios(arm["timing"], old["timing"], NQUESTIONS))
        if arm["baseline_time_over_arm"]:
            arm["speed_ci95"] = intervals(groups[n],groups[REFERENCE])


def csv_text(arms):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment","anchors","oldest","anchor_pct","RT_pct","BT_pct","RT_BT_pct",
                     "delta_vs_32_pp","paired_ci_low","paired_ci_high","adjusted_ci_low","adjusted_ci_high",
                     "gained","lost", *[k+"_pct" for k in ovo.EXPECTED], "mean_visual_tokens","mean_LF_tokens",
                     "compression_ms_per_frame","write_fps","read_ms","response_p50_ms","response_p95_ms",
                     "write_plus_read_s_per_min","end_to_end_s_per_min","peak_allocated_GiB"])
    for n in sorted(arms):
        arm = arms[n]
        s,t = arm["scores"], arm["timing"]
        flips=arm.get("flips",{}).get("all",{})
        writer.writerow([arm["experiment"], n, BUDGET-n, 100*n/BUDGET, s["RT"], s["BT"], s["RT_BT"],
                         arm.get("delta_pp",{}).get("RT_BT",0), *arm.get("ci95_pp",{}).get("RT_BT",[None,None]),
                         *arm.get("adjusted_rt_bt_ci_pp",[None,None]), flips.get("gained"), flips.get("lost"),
                         *[s["tasks_pct"][k] for k in ovo.EXPECTED], t["mean_visual_tokens"], t["mean_added"],
                         t["compression_ms_per_frame"], t["write_fps"], t["read_ms"]["mean"], t["option_ms_p50"],
                         t["option_ms_p95"], (t["write_s"]+t["read_after_flush_s"])/t["prefix_minutes"],
                         t["seconds_per_video_minute"], t["peak_allocated_bytes"]/1024**3])
    return buf.getvalue()


def summarize(study):
    groups = {REFERENCE:[study.base.read(OURS,i) for i in range(NVIDEOS)]}
    for n in TRIALS:
        groups[n] = [study.read(n,i) for i in range(NVIDEOS)]
    arms = {}
    for n,rows in groups.items():
        qa = [q for r in rows for q in r["questions"]]
        pred = {q["id"]:q["prediction"] for q in qa}
        require(len(qa) == len(pred) == NQUESTIONS, "Incomplete question count")
        panel = [rows[i] for i in sorted(study.base.panel)]
        entry = dict(experiment="014" if n == REFERENCE else "015", anchors=n, oldest=BUDGET-n,
                     scores=scores(qa), timing=stages(rows), panel=stages(panel), predictions_by_id=pred,
                     panel_all_idle=all(r["gpu_class"]=="idle" for r in panel))
        if n == REFERENCE:
            require(all(entry[k] == study.reference[k] for k in ("scores","predictions_by_id","timing")),
                    "014 per-video Ours records differ from submitted measurements")
        else:
            entry.update(compact(rows))
            entry["counts_by_frame"] = np.sum([r["counts_by_frame"] for r in rows],axis=0).tolist()
        arms[n] = entry
    compare(groups, arms)
    result = dict(config=study.config, verification=study.verification, videos=NVIDEOS, questions=NQUESTIONS,
                  bootstrap_repeats=REPEATS, arms=arms)
    text = csv_text(arms)
    save(study.target,result)
    path = study.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(text, "015 汇总已保存", study.target, path, flush=True)
    return result
