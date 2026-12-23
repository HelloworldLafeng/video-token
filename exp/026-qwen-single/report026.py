"""Reuse 014 scoring, timing and peak allocation definitions for one new row."""
import csv
import io
import json

from plan026 import (CELLS, METHOD, NFRAMES, NQUESTIONS, NVIDEOS, REF25, SHA25,
                     fingerprint, require, save)
from report014 import compact, scores, stages


def check_025(qa):
    """Read archived diagnostics only after timing. Never remove or replace measured questions."""
    ref = json.loads(REF25.read_bytes())
    require(fingerprint(ref)==SHA25,"025 archive changed")
    questions = {a["id"]:a for a in qa}
    different = dict(layout=[],prediction=[],visual_tokens=[])
    maximum = 0.
    for row in ref["records"]:
        key = row["id"]
        prior = row["arms"][METHOD]
        current = questions[key]
        require(current["frames"]==row["frames"] and current["task"]==row["task"],"025 prefix changed")
        for label,field in (("layout","layout_sha256"),("prediction","prediction"),("visual_tokens","visual_tokens")):
            if prior["visual" if label=="visual_tokens" else label] != current[field]:
                different[label].append(key)
        maximum = max(maximum,max(abs(a-b) for a,b in zip(current["logits"],prior["logits"],strict=True)))
    return dict(checked=len(ref["records"]),mismatches=different,max_logit_error=maximum)


def csv_text(item):
    s,t = item["scores"],item["timing"]
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["method","RT_pct","BT_pct","RT_BT_pct","response_p50_ms","response_p95_ms",
                     "write_s_per_min","end_to_end_s_per_min","peak_allocated_GiB","write_fps",
                     "refresh_ms","read_after_flush_ms","response_ms","mean_visual_positions",
                     "projected_tokens",*s["tasks_pct"]])
    writer.writerow(["VASTER (single-frame)",s["RT"],s["BT"],s["RT_BT"],t["response_ms"]["p50"],
                     t["response_ms"]["p95"],t["write_s_per_video_minute"],t["seconds_per_video_minute"],
                     t["peak_allocated_bytes"]/2**30,t["write_fps"],t["refresh_ms"]["mean"],
                     t["read_ms"]["mean"],t["response_ms"]["mean"],t["mean_visual_tokens"],
                     t["projected_tokens"],*s["tasks_pct"].values()])
    return buf.getvalue()


def summarize(run):
    rows = [run.read(METHOD,i) for i in run.indices]
    qa = [q for row in rows for q in row["questions"]]
    require(len(rows)==NVIDEOS and len(qa)==len({a["id"] for a in qa})==NQUESTIONS
            and sum(r["frames"] for r in rows)==NFRAMES, "Incomplete 026 run")
    subset = [rows[i] for i in sorted(run.panel)]
    require(len(subset)==128,"Unexpected 014 panel")
    stat = stages(rows)
    require(len(stat["gpus"])==1 and stat["projected_tokens"]==
            sum(r["questions"][-1]["grids_encoded"] for r in rows)*CELLS,
            "Wrong hardware or emitted grid total")
    item = dict(scores=scores(qa),timing=stat,panel=stages(subset),
                panel_all_idle=all(r["gpu_class"]=="idle" for r in subset),
                predictions_by_id={a["id"]:a["prediction"] for a in qa},
                question_stats={a["id"]:{k:v for k,v in a.items() if k not in
                                ("id","answer","prediction","prefix","time","last_pts")} for a in qa},
                **compact(rows))
    check = check_025(qa)
    result = dict(config=run.config,verification=run.verification,videos=NVIDEOS,frames=NFRAMES,
                  questions=NQUESTIONS,table={METHOD:item},check_025=check)
    save(run.target,result)
    text = csv_text(item)
    run.target.with_suffix(".csv").write_text(text,encoding="utf-8-sig",newline="")
    print(text)
    print("025 matches checked:",check["checked"],"changes:",
          {k:len(v) for k,v in check["mismatches"].items()},"max logit error:",check["max_logit_error"])
    return result
