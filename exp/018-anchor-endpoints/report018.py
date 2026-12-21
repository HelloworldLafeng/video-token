"""Read the published 014 baseline and compare 018's two endpoints on identical questions."""
import os

import numpy as np

from plan018 import BUDGET, NQUESTIONS, NVIDEOS, OURS, REFERENCE, TRIALS, ovo, require, save
from report014 import compact, stages
from report015 import csv_text
from metrics import REPEATS, scores
from summary import bootstrap


def reference_questions(study):
    preds = study.reference["predictions_by_id"]
    groups = [[dict(id=q["id"], task=q["task"], answer=q["answer"], prediction=preds[q["id"]])
               for q in study.base.items[v]] for v in study.base.videos]
    qa = [q for group in groups for q in group]
    require(len(qa) == len(preds) == len({q["id"] for q in qa}) == NQUESTIONS
            and scores(qa) == study.reference["scores"], "014 predictions do not reproduce 014 scores")
    return groups


def compare(groups, arms):
    # 008 bootstrap uses column D for denominators. All three methods share the same draws.
    columns = {letter: groups[n] for letter, n in zip("ABD", (*TRIALS, REFERENCE), strict=True)}
    draws = bootstrap(columns, REPEATS)
    old = arms[REFERENCE]["scores"]
    for j, n in enumerate(TRIALS):
        arm = arms[n]
        differences = {k: v[:, j] - v[:, 3] for k, v in draws.items()}
        arm["ci95_pp"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in differences.items()}
        arm["adjusted_rt_bt_ci_pp"] = np.percentile(differences["RT_BT"], [1.25, 98.75]).tolist()
        arm["delta_pp"] = {k: arm["scores"][k] - old[k] for k in ("RT", "BT", "RT_BT", "micro_pct")}
        flips = {k: dict(gained=0, lost=0) for k in (*ovo.EXPECTED, "all")}
        for task in ovo.EXPECTED:
            arm["delta_pp"][task] = arm["scores"]["tasks_pct"][task] - old["tasks_pct"][task]
        for before, after in zip(groups[REFERENCE], groups[n], strict=True):
            for a, b in zip(before, after, strict=True):
                require(all(a[k] == b[k] for k in ("id", "task", "answer")), "Unpaired questions")
                left, right = a["prediction"] == a["answer"], b["prediction"] == b["answer"]
                if left != right:
                    for key in ("all", b["task"]):
                        flips[key]["gained" if right else "lost"] += 1
        arm["flips"] = flips


def summarize(study):
    groups = {REFERENCE: reference_questions(study)}
    ref = study.reference
    arms = {REFERENCE: dict(experiment="014", anchors=REFERENCE, oldest=BUDGET-REFERENCE,
                            scores=ref["scores"], timing=ref["timing"], predictions_by_id=ref["predictions_by_id"])}
    for n in TRIALS:
        rows = [study.read(n, i) for i in range(NVIDEOS)]
        groups[n] = [row["questions"] for row in rows]
        qa = [q for group in groups[n] for q in group]
        pred = {q["id"]: q["prediction"] for q in qa}
        require(len(qa) == NQUESTIONS and pred.keys() == ref["predictions_by_id"].keys(), "Incomplete results")
        timing = stages(rows)
        for field in ("visual_tokens", "added", "inputs", "input_tokens"):
            for stat in ("mean_", "max_"):
                require(timing[stat+field] == ref["timing"][stat+field], f"014 length mismatch: {stat}{field}")
        arms[n] = dict(experiment="018", anchors=n, oldest=BUDGET-n, scores=scores(qa),
                       predictions_by_id=pred, timing=timing, **compact(rows))
    compare(groups, arms)
    matched = sum(len(groups[REFERENCE][i]) for i in range(NVIDEOS) if study.base.path(OURS, i).is_file())
    result = dict(config=study.config, verification=study.verification, videos=NVIDEOS, questions=NQUESTIONS,
                  paired_014_predictions=NQUESTIONS, checked_014_question_layouts=matched,
                  checked_endpoint_question_layouts=NQUESTIONS, bootstrap_repeats=REPEATS, arms=arms)
    text = csv_text(arms)
    save(study.target, result)
    path = study.target.with_suffix(".csv")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8-sig", newline="")
    tmp.replace(path)
    print(text, "018 汇总已保存", study.target, path, flush=True)
    return result
