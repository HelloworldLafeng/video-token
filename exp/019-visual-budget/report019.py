"""Accuracy and read cost at each sparse budget, including three doubling steps."""
import csv
import io
import os

from plan019 import BUDGETS, NFRAMES, NQUESTIONS, NVIDEOS, OURS, REFERENCE, TRIALS, require, save
from report018 import reference_questions
from report014 import compact, stages
from metrics import scores


def difference(current, other):
    scores_now, scores_old = current["scores"], other["scores"]
    now, old = current["timing"], other["timing"]
    return dict(rt_bt_pp=scores_now["RT_BT"] - scores_old["RT_BT"],
                read_ms=now["read_ms"]["mean"] - old["read_ms"]["mean"],
                visual_tokens=now["mean_visual_tokens"] - old["mean_visual_tokens"])


def csv_text(arms):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment", "budget", "anchors", "sweep", "RT_pct", "BT_pct", "RT_BT_pct",
                     "read_ms_mean", "mean_visual_tokens", "mean_LF_tokens", "mean_input_tokens",
                     "delta_vs_64_pp", "read_delta_vs_64_ms", "delta_vs_half_pp",
                     "read_delta_vs_half_ms", "visual_delta_vs_half", "gained_vs_64", "lost_vs_64"])
    for b in BUDGETS:
        arm = arms[b]
        s, t = arm["scores"], arm["timing"]
        base, step = arm["vs_64"], arm.get("vs_half", {})
        writer.writerow([arm["experiment"], b, b//2, b//2, s["RT"], s["BT"], s["RT_BT"],
                         t["read_ms"]["mean"], t["mean_visual_tokens"], t["mean_added"], t["mean_input_tokens"],
                         base["rt_bt_pp"], base["read_ms"], step.get("rt_bt_pp"), step.get("read_ms"),
                         step.get("visual_tokens"), base["gained"], base["lost"]])
    return buf.getvalue()


def summarize(study):
    original = [q for group in reference_questions(study) for q in group]
    ref = study.reference
    arms = {REFERENCE: dict(experiment="014", budget=REFERENCE, anchors=REFERENCE//2, sweep=REFERENCE//2,
                            scores=ref["scores"], timing=ref["timing"], panel=ref["panel"],
                            predictions_by_id=ref["predictions_by_id"])}
    text_lengths = None
    for b in TRIALS:
        rows = [study.read(b, i) for i in range(NVIDEOS)]
        qa = [q for row in rows for q in row["questions"]]
        predictions = {q["id"]: q["prediction"] for q in qa}
        require(len(qa) == NQUESTIONS and predictions.keys() == ref["predictions_by_id"].keys()
                and sum(r["frames"] for r in rows) == NFRAMES, "Incomplete 019 measurements")
        require(all(all(q[k] == old[k] for k in ("id", "task", "answer"))
                    for q, old in zip(qa, original, strict=True)), "Unpaired questions")
        lengths = [q["input_tokens"] - q["inputs"] for q in qa]
        if text_lengths is None:
            text_lengths = lengths
        require(lengths == text_lengths, "Non-visual prompt changed across budgets")
        t = stages(rows)
        # No assumption that doubling the window budget doubles the final input length.
        require(abs(t["mean_input_tokens"] - t["mean_inputs"]
                    - (ref["timing"]["mean_input_tokens"] - ref["timing"]["mean_inputs"])) < 1e-6,
                "Average text length differs from 014")
        panel = stages([rows[i] for i in sorted(study.base.panel)])
        arms[b] = dict(experiment="019", budget=b, anchors=b//2, sweep=b//2,
                       scores=scores(qa), timing=t, panel=panel, predictions_by_id=predictions,
                       **compact(rows))
    for b in BUDGETS:
        arm = arms[b]
        gained = lost = 0
        for q in original:
            before = q["prediction"] == q["answer"]
            after = arm["predictions_by_id"][q["id"]] == q["answer"]
            gained += int(after and not before)
            lost += int(before and not after)
        arm["vs_64"] = dict(**difference(arm, arms[REFERENCE]), gained=gained, lost=lost)
        if b//2 in arms:
            arm["vs_half"] = difference(arm, arms[b//2])

    checked = sum(len(study.base.items[v]) for i, v in enumerate(study.base.videos)
                  if study.base.path(OURS, i).is_file())
    result = dict(config=study.config, verification=study.verification, videos=NVIDEOS, questions=NQUESTIONS,
                  paired_014_predictions=NQUESTIONS, checked_014_question_prompts=checked, arms=arms,
                  same_gpu_model=all(r["timing"]["gpus"] == ref["timing"]["gpus"] for r in arms.values()))
    text = csv_text(arms)
    save(study.target, result)
    path = study.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(text, "019 汇总已保存", study.target, path, flush=True)
    return result
