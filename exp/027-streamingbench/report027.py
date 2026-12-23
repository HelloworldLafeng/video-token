"""All eight rows, one shared set of questions, timestamps and frame digests."""
import csv
import io
import json
import os

from plan027 import BACKBONES, LABEL, ROWS, TASKS, require
from report014 import compact, stages
from report024 import timing as paired_timing


def score(qa,task_counts=TASKS):
    total = sum(task_counts.values())
    require(len(qa)==total and len({a["id"] for a in qa})==total,"Incomplete question coverage")
    matches = {k:0 for k in TASKS}
    counts = {k:0 for k in TASKS}
    for a in qa:
        counts[a["task"]] += 1
        matches[a["task"]] += int(a["prediction"]==a["answer"])
    require(counts == task_counts,"Task counts changed")
    pct = {k:100*matches[k]/v for k,v in counts.items()}
    return dict(questions=len(qa),correct=sum(matches.values()),accuracy=100*sum(matches.values())/len(qa),
                task_counts=counts,task_correct=matches,tasks_pct=pct,macro_pct=sum(pct.values())/len(pct))


def csv_text(table,scope):
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator="\n")
    w.writerow(["backbone","method","encoding","correct","questions","Real_Time_pct","response_p50_ms",
                "response_p95_ms","write_s_per_min","end_to_end_s_per_min","peak_allocated_GiB",
                "write_fps","refresh_ms","read_after_flush_ms","response_ms","shared_videos",
                "projected_tokens","macro_pct",*TASKS,"scope","videos"])
    for key in ROWS:
        item = table[key]
        t,s = item["timing"],item["scores"]
        w.writerow([item["backbone"],item["method"],item["encoding"],s["correct"],s["questions"],
                    s["accuracy"],t["response_ms"]["p50"],t["response_ms"]["p95"],
                    t["write_s_per_video_minute"],t["seconds_per_video_minute"],t["peak_allocated_bytes"]/2**30,
                    t["write_fps"],t["refresh_ms"]["mean"],t["read_ms"]["mean"],t["response_ms"]["mean"],
                    t["classes"].get("shared",0),t["projected_tokens"],s["macro_pct"],
                    *(s["tasks_pct"][k] for k in TASKS),scope,t["videos"]])
    return buf.getvalue()


def write_atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf8",newline="")
    os.replace(tmp,path)


def summarize(run):
    table,questions = {},{}
    for i in run.indices:
        for a,q in zip(run.verified[i]["prefixes"],run.items[run.videos[i]],strict=True):
            questions[q["id"]] = dict(a,video_index=i,task=q["task"],answer=q["answer"],
                                       frames_required=q["frames"])
    require(len(questions)==run.nquestions,"Question count mismatch")
    template = None
    for key,method in ROWS.items():
        rows = [run.read(key,i) for i in run.indices]
        qa = [a for row in rows for a in row["questions"]]
        require([a["id"] for a in qa]==list(questions),"Unpaired question order")
        paired = key in ("qwen_hermes","qwen_fluxmem")
        timing = paired_timing if paired else stages
        t = timing(rows)
        require(t["videos"]==len(run.videos) and t["frames"]==run.verification["frames"]
                and t["questions"]==run.nquestions,
                f"Invalid scope for {key}")
        if key.startswith("qwen_"):
            texts = [a["text_tokens"] for a in qa]
            if template is None:
                template = texts
            require(template == texts, "Inconsistent Qwen prompt lengths")
        subset = [rows[i] for i in sorted(run.panel)]
        table[key] = dict(backbone=BACKBONES[key.split("_")[0]],
                          method="FluxMem" if key=="qwen_fluxmem" else LABEL[method],
                          encoding="paired" if paired else "single",scores=score(qa,run.task_counts),timing=t,
                          panel=timing(subset),panel_all_idle=all(r["gpu_class"]=="idle" for r in subset),
                          predictions_by_id={a["id"]:a["prediction"] for a in qa},
                          question_stats={a["id"]:{k:v for k,v in a.items() if k not in
                              ("id","task","answer","prediction","last_pts","time","prefix","frames")} for a in qa},
                          **compact(rows))
    require(len({gpu for row in table.values() for gpu in row["timing"]["gpus"]})==1,
            "Mixed GPU models across the eight rows")
    result = dict(config=run.config,verification=run.verification,videos=len(run.videos),questions=run.nquestions,
                  frames=run.verification["frames"],
                  question_inputs=questions,video_digests=[run.verified[i]["digest"] for i in run.indices],
                  table=table)
    text = csv_text(table,run.config["scope"])
    write_atomic(run.target,json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    write_atomic(run.target.with_suffix(".csv"),text)
    print(text)
    return result
