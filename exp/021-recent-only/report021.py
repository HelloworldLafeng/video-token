"""Compare each recent-only readout to 014 on the same question IDs."""
import csv
import io
import os
from statistics import mean

from plan021 import LABELS, NFRAMES, NQUESTIONS, NVIDEOS, OURS, RECENT, ovo, require, save
from report018 import reference_questions
from metrics import latency, scores


def contrast(arms, labels, after, before):
    """All signs, gains and losses are for changing from before to after."""
    new, old = arms[after], arms[before]
    flips = {key:dict(gained=0, lost=0) for key in ("all", "RT", "BT", *ovo.EXPECTED)}
    for q in labels:
        a = new["predictions_by_id"][q["id"]] == q["answer"]
        b = old["predictions_by_id"][q["id"]] == q["answer"]
        if a != b:
            for key in ("all", "RT" if q["task"] in ovo.TASKS["RT"] else "BT", q["task"]):
                flips[key]["gained" if a else "lost"] += 1
    delta = {k:new["scores"][k]-old["scores"][k] for k in ("RT", "BT", "RT_BT", "micro_pct")}
    for task in ovo.EXPECTED:
        delta[task] = new["scores"]["tasks_pct"][task] - old["scores"]["tasks_pct"][task]
    return dict(after=after, before=before, delta_pp=delta, flips=flips,
                visual_tokens=new["mean_visual_tokens"]-old["mean_visual_tokens"],
                read_ms=new["read_ms"]["mean"]-old["read_ms"]["mean"])


def csv_text(arms, comparisons):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment", "arm", "sparse_budget", "recent_frames", "RT_pct", "BT_pct", "RT_BT_pct",
                     "mean_visual_tokens", "mean_LF_tokens", "mean_input_tokens", "read_ms_mean",
                     "full_minus_arm_RT_pp", "full_minus_arm_BT_pp", "full_minus_arm_RT_BT_pp",
                     "gained_by_full", "lost_by_full", *[k+"_pct" for k in ovo.EXPECTED]])
    for label in LABELS:
        arm = arms[label]
        s = arm["scores"]
        d = comparisons.get("full014_minus_"+label)
        writer.writerow([arm["experiment"], label, arm["sparse_budget"], arm["recent_frames"],
                         s["RT"], s["BT"], s["RT_BT"], arm["mean_visual_tokens"], arm["mean_added"],
                         arm["mean_input_tokens"], arm["read_ms"]["mean"],
                         *[d["delta_pp"][k] if d else 0 for k in ("RT", "BT", "RT_BT")],
                         *[d["flips"]["all"][k] if d else 0 for k in ("gained", "lost")],
                         *[s["tasks_pct"][k] for k in ovo.EXPECTED]])
    return buf.getvalue()


def summarize(run):
    labels = [q for group in reference_questions(run) for q in group]
    rows = [run.read(OURS, i) for i in range(NVIDEOS)]
    qa = [q for row in rows for q in row["questions"]]
    require(len(qa) == NQUESTIONS and sum(r["frames"] for r in rows) == NFRAMES
            and all(all(q[k] == ref[k] for k in ("id", "task", "answer"))
                    for q, ref in zip(qa, labels, strict=True)), "Incomplete or unpaired questions")
    ref = run.reference
    fields = ("visual_tokens", "added", "inputs", "input_tokens")
    t = ref["timing"]
    arms = {"full014": dict(experiment="014", recent_frames=3, sparse_budget=64, scores=ref["scores"],
                            predictions_by_id=ref["predictions_by_id"], read_ms=t["read_ms"],
                            **{"mean_"+k:t["mean_"+k] for k in fields})}
    for n in RECENT:
        reads = [q["readouts"][str(n)] for q in qa]
        pred = {q["id"]:a["prediction"] for q, a in zip(qa, reads, strict=True)}
        require(len(pred) == NQUESTIONS and pred.keys() == ref["predictions_by_id"].keys(),
                "Question roster changed")
        require(abs(mean(a["input_tokens"] - a["inputs"] for a in reads)
                    - (t["mean_input_tokens"] - t["mean_inputs"])) < 1e-6, "014 prompt length changed")
        arms[f"recent{n}"] = dict(experiment="021", recent_frames=n, sparse_budget=0,
                                  scores=scores([dict(q, prediction=pred[q["id"]]) for q in labels]),
                                  predictions_by_id=pred, read_ms=latency([a["read_s"] for a in reads]),
                                  **{"mean_"+k:mean(a[k] for a in reads) for k in fields})
    pairs = [("full014", f"recent{n}") for n in RECENT] + [("recent3","recent2"), ("recent2","recent1")]
    comparisons = {f"{a}_minus_{b}":contrast(arms, labels, a, b) for a,b in pairs}
    checked = sum(len(row["questions"]) for i,row in enumerate(rows) if run.base.path(OURS, i).is_file())
    result = dict(config=run.config, verification=run.verification, videos=NVIDEOS, questions=NQUESTIONS,
                  paired_014_predictions=NQUESTIONS, checked_014_prompt_lengths=checked,
                  shared_run=dict(frames=NFRAMES, forwards=sum(r["single_readouts"] for r in rows),
                                  cumulative_worker_s=sum(r["wall_s"] for r in rows),
                                  gpu_types=sorted({r["gpu"] for r in rows})),
                  arms=arms, comparisons=comparisons)
    text = csv_text(arms, comparisons)
    save(run.target, result)
    path = run.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(text, "021 full014 - recent3", comparisons["full014_minus_recent3"], flush=True)
    return result
