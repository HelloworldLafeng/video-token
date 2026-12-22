"""One comparison: the effect of restoring complete recent frames at B=16."""
import csv
import io
import os

from plan020 import BUDGET, NFRAMES, NQUESTIONS, NVIDEOS, OURS, ovo, require, save
from report018 import reference_questions
from report014 import compact, stages
from metrics import scores


def compare(sparse, recent, arms):
    gains = {k: dict(gained=0, lost=0) for k in ("all", "RT", "BT", *ovo.EXPECTED)}
    for q, r in zip(sparse, recent, strict=True):
        require(all(q[k] == r[k] for k in ("id", "task", "answer")), "Unpaired questions")
        before, after = q["prediction"] == q["answer"], r["prediction"] == r["answer"]
        if before != after:
            for key in ("all", "RT" if q["task"] in ovo.TASKS["RT"] else "BT", q["task"]):
                gains[key]["gained" if after else "lost"] += 1
    s, r = arms[0]["timing"], arms[3]["timing"]
    delta = {k+"_pp": arms[3]["scores"][k] - arms[0]["scores"][k] for k in ("RT", "BT", "RT_BT")}
    return dict(**delta, flips=gains, visual_tokens=r["mean_visual_tokens"] - s["mean_visual_tokens"],
                read_ms=r["read_ms"]["mean"] - s["read_ms"]["mean"])


def summarize(study):
    recent = [q for group in reference_questions(study) for q in group]
    rows = [study.read(i) for i in range(NVIDEOS)]
    sparse = [q for row in rows for q in row["questions"]]
    pred = {q["id"]:q["prediction"] for q in sparse}
    ref = study.reference
    require(len(sparse) == NQUESTIONS and pred.keys() == ref["predictions_by_id"].keys()
            and sum(r["frames"] for r in rows) == NFRAMES, "Incomplete 020 measurements")
    timing = stages(rows)
    require(abs((timing["mean_input_tokens"] - timing["mean_inputs"])
                - (ref["timing"]["mean_input_tokens"] - ref["timing"]["mean_inputs"])) < 1e-6,
            "Prompt length changed")
    arms = {
        0: dict(experiment="020", recent_frames=0, scores=scores(sparse), timing=timing,
                predictions_by_id=pred, **compact(rows)),
        3: dict(experiment="019", recent_frames=3, scores=ref["scores"], timing=ref["timing"],
                predictions_by_id=ref["predictions_by_id"]),
    }
    delta = compare(sparse, recent, arms)
    checked = sum(len(row["questions"]) for i, row in enumerate(rows)
                  if study.previous.path(OURS, i).is_file())
    result = dict(config=study.config, verification=study.verification, videos=NVIDEOS, questions=NQUESTIONS,
                  paired_019_predictions=NQUESTIONS, checked_019_sparse_positions=checked, arms=arms,
                  recent3_minus_sparse=delta)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment", "budget", "recent_frames", "RT_pct", "BT_pct", "RT_BT_pct",
                     "mean_visual_tokens", "mean_LF_tokens", "mean_input_tokens", "read_ms_mean",
                     "delta_vs_R0_pp", "gained_vs_R0", "lost_vs_R0", *[k+"_pct" for k in ovo.EXPECTED]])
    for n, arm in arms.items():
        s, t = arm["scores"], arm["timing"]
        writer.writerow([arm["experiment"], BUDGET, n, s["RT"], s["BT"], s["RT_BT"], t["mean_visual_tokens"],
                         t["mean_added"], t["mean_input_tokens"], t["read_ms"]["mean"],
                         delta["RT_BT_pp"] if n else 0, delta["flips"]["all"]["gained"] if n else 0,
                         delta["flips"]["all"]["lost"] if n else 0, *[s["tasks_pct"][k] for k in ovo.EXPECTED]])
    save(study.target, result)
    path = study.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(buf.getvalue(), "020 R3 - R0", delta, "matched sparse layouts:", checked, flush=True)
    return result
