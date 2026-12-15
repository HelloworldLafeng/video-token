"""Paired comparisons with the read-only 007 control. No model imports."""
from collections import Counter
from datetime import datetime, timezone
import json
import subprocess

import numpy as np

from study import BASE_METHOD, HERE, VARIANTS, ovo, require, save
from report import scores

TASKS = tuple(ovo.EXPECTED)
METRICS = ("HLD", "RT", "BT", "RT_BT", "EPM", "ASI")
# Coefficients applied to [A, B, C, D] in that order.
WEIGHTS = {"B-A": (-1, 1, 0, 0), "C-A": (-1, 0, 1, 0), "D-A": (-1, 0, 0, 1),
           "D-C": (0, 0, -1, 1), "D-B": (0, -1, 0, 1), "D-C-B+A": (1, -1, -1, 1)}
PRIMARY = ("B-A", "C-A", "D-A")


def baseline(run, rows):
    """No partial pairing: fall back to published point estimates if old records are unavailable."""
    try:
        run.old.initialize()
        result = []
        keys = ("id", "task", "answer", "time", "frames", "last_pts", "prefix",
                "base_positions_sha256", "base_tokens", "extra_tokens", "visual_tokens")
        for i, row in enumerate(rows):
            old = run.old.read(BASE_METHOD, i)
            for a, b in zip(old["questions"], row["questions"]):
                require(all(a[k] == b[k] for k in keys), f"007 prefix or positions differ, id={b['id']}")
            result.append(old["questions"])
        if run.full:
            ref = run.reference["methods"][BASE_METHOD]["scores"]
            require(scores([q for group in result for q in group]) == ref, "007 scores disagree with published A")
        return result, "paired"
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        print("无法完成与 A 的逐题核验，仅使用已提交的 007 全集汇总，不重跑 A。", exc)
        return None, f"not paired: {type(exc).__name__}"


def metric_values(score):
    return {**score["tasks_pct"], **{k: score[k] for k in ("RT", "BT", "RT_BT", "micro_pct")}}


def diagnostics(questions):
    hld = [q for q in questions if q["task"] == "HLD"]
    other = [q for q in questions if q["task"] != "HLD"]
    result = dict(hld_correct=sum(q["prediction"] == q["answer"] for q in hld),
                  hld_count=len(hld), other_correct=sum(q["prediction"] == q["answer"] for q in other),
                  other_count=len(other), hld_predicted_letters=dict(Counter(q["prediction"] for q in hld)))
    if hld and "logits" in hld[0]:
        margins = []
        for q in hld:
            logits = q["logits"]
            i = ord(q["answer"]) - ord("A")
            margins.append(logits[i] - max(logits[:i] + logits[i+1:]))
        result["hld_margin_mean"] = float(np.mean(margins))
        result["hld_margin_median"] = float(np.median(margins))
    return result


def flips(before, after):
    changes = {}
    for group in ("HLD", "other"):
        pairs = [(x["prediction"] == x["answer"], y["prediction"] == y["answer"])
                 for x, y in zip(before, after) if (x["task"] == "HLD") == (group == "HLD")]
        counts = Counter(pairs)
        changes[group] = dict(gained=counts[False, True], lost=counts[True, False],
                              both_right=counts[True, True], both_wrong=counts[False, False])
    return changes


def bootstrap(groups, repeats=2000):
    """Draw whole videos within each disjoint RT/BT stratum. Reuse draws across all readouts."""
    rng = np.random.default_rng(ovo.SEED)
    draws = {}
    for category, tasks in ovo.TASKS.items():
        counts = np.zeros((len(groups["D"]), len(tasks), 5))
        for j, arm in enumerate("ABCD"):
            if arm not in groups:
                continue
            for i, items in enumerate(groups[arm]):
                for q in items:
                    if q["task"] in tasks:
                        k = tasks.index(q["task"])
                        counts[i, k, j] += q["prediction"] == q["answer"]
                        if arm == "D":
                            counts[i, k, 4] += 1
        data = counts[counts[:, :, 4].sum(axis=1) > 0]
        samples = np.empty((repeats, len(tasks), 4))
        for i in range(repeats):
            total = data[rng.integers(0, len(data), len(data))].sum(axis=0)
            require((total[:, 4] > 0).all(), "Bootstrap draw missing task")
            samples[i] = 100 * total[:, :4] / total[:, 4:]
        draws[category] = samples.mean(axis=1)
        for k, task in enumerate(tasks):
            draws[task] = samples[:, k]
    draws["RT_BT"] = (draws["RT"] + draws["BT"]) / 2
    return draws


def comparisons(stats, groups, full):
    out = {}
    draws = bootstrap(groups) if full else {}
    for key, weights in WEIGHTS.items():
        terms = [(arm, weight) for arm, weight in zip("ABCD", weights) if weight]
        if any(arm not in stats for arm, _ in terms):
            continue
        vals = {arm: metric_values(stats[arm]["scores"]) for arm, _ in terms}
        delta = {m: sum(w * vals[arm][m] for arm, w in terms)
                 for m in (*TASKS, "RT", "BT", "RT_BT", "micro_pct")
                 if all(v.get(m) is not None for v in vals.values())}
        paired = all(arm in groups for arm, _ in terms)
        item = dict(delta_pp=delta, paired=paired)
        if paired and len(terms) == 2:
            new, old = key.split("-")
            item["flips"] = flips(*[[q for video in groups[k] for q in video] for k in (old, new)])
        if full and paired:
            item["ci95_pp"] = {m: np.percentile(draws[m] @ weights, [2.5, 97.5]).tolist() for m in METRICS}
            if key in PRIMARY:
                tail = 2.5 / len(PRIMARY)
                item["hld_bonferroni_ci_pp"] = np.percentile(draws["HLD"] @ weights, [tail, 100-tail]).tolist()
        out[key] = item
    return out


def summarize(run):
    rows = [run.read(BASE_METHOD, i) for i in range(len(run.videos))]
    old, status = baseline(run, rows)
    groups, stats = {}, {}
    if old is not None:
        groups["A"] = old
    elif run.full:
        ref = run.reference["methods"][BASE_METHOD]["scores"]
        hits = round(ovo.EXPECTED["HLD"] * ref["tasks_pct"]["HLD"] / 100)
        stats["A"] = dict(scores=ref, hld_correct=hits, hld_count=ovo.EXPECTED["HLD"],
                          other_correct=round(ref["micro_pct"] * ref["questions"] / 100)-hits,
                          other_count=ref["questions"]-ovo.EXPECTED["HLD"])
    for arm in VARIANTS:
        groups[arm] = [[dict(q, **q["readouts"][arm]) for q in row["questions"]] for row in rows]
    for arm, group in groups.items():
        questions = [q for video in group for q in video]
        stats[arm] = dict(scores=scores(questions), **diagnostics(questions))
    for arm, entry in stats.items():
        print(arm, "HLD", entry["hld_correct"], "/", entry["hld_count"], metric_values(entry["scores"]))
    contrasts = comparisons(stats, groups, run.full)
    for label, comparison in contrasts.items():
        print(label, "HLD pp", comparison["delta_pp"].get("HLD"),
              "CI95", comparison.get("ci95_pp", {}).get("HLD"))
    result = dict(config=run.config, videos=len(rows), reference_status=status,
                  arms=stats, comparisons=contrasts, bootstrap_replicates=2000 if run.full else 0,
                  shared_run=dict(frames=sum(row["frames"] for row in rows),
                                  cumulative_worker_seconds=sum(row["wall_s"] for row in rows),
                                  gpus=sorted({row["gpu"] for row in rows}),
                                  peak_bytes=max(row["peak_bytes"] for row in rows)))
    # Keep only compact HLD diagnostics in Git. 007 did not record per-option logits.
    result["hld_details"] = [
        dict(id=q["id"], answer=q["answer"], video_index=i,
             A=old[i][j]["prediction"] if old is not None else None,
             **{arm: q["readouts"][arm]["logits"] for arm in VARIANTS})
        for i, row in enumerate(rows) for j, q in enumerate(row["questions"]) if q["task"] == "HLD"]
    save(run.target, result)
    print("汇总已保存", run.target, flush=True)
    return result


def register(run, result, push):
    require(run.full and result["videos"] == 512, "Only complete 008 runs can be submitted")
    root = HERE.parents[1]
    target = run.target.relative_to(root).as_posix()
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{run.config['code'][:10]}](../{target})"
    hits = " / ".join(str(result["arms"][k]["hld_correct"]) for k in "ABCD")
    pairing = "已核对逐题配对" if result["reference_status"] == "paired" else "A 仅用已提交汇总"
    changes = {}
    for doc in docs:
        path = root / doc
        original = subprocess.check_output(["git", "show", "HEAD:" + doc], cwd=root, encoding="utf8")
        text = original
        if target not in text:
            if doc == docs[0]:
                text = text.replace("| 008 入口已实现，服务器未运行 |", "| 已评测 512 个视频、1,468 题 |")
                text = text.replace("| 待验证（008） |", "| 见 008 服务器记录 |")
                line = f"- {date} UTC · {run.name} · A/B/C/D 的 HLD 命中数（共 186 题）为 {hits} · {pairing} · {link}"
            else:
                line = f"| 008-{run.name} | 复用 007 模型和 OVO 视频，512 个视频、1,468 题 · {link} |"
            text = text.rstrip() + "\n" + line + "\n"
        require(path.read_text(encoding="utf8") in (original, text), f"Unrelated edits in {doc}")
        changes[path] = text
    if push:
        subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root, check=True)
    for path, text in changes.items():
        path.write_text(text, encoding="utf8")
    if push:
        paths = docs + [target]
        subprocess.run(["git", "add", "--", *paths], cwd=root, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=root).returncode:
            subprocess.run(["git", "commit", "-m", f"登记实验 008 {run.name} 读出消融结果",
                            "--", *paths], cwd=root, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=root, check=True)
