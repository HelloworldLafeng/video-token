"""OVO accuracy, stage timings, paired bootstrap and narrowly scoped result registration."""
from collections import defaultdict
from datetime import datetime, timezone
import json
import subprocess

import numpy as np

from protocol import HERE, OURS, REPORT_GROUPS, TASKS, require, save


def scores(questions):
    tasks = defaultdict(list)
    for a in questions:
        tasks[a["task"]].append(a["prediction"] == a["answer"])
    by_task = {t: 100 * sum(v) / len(v) for t, v in sorted(tasks.items())}
    categories = {k: float(np.mean([by_task[t] for t in group])) if all(t in by_task for t in group)
                  else None for k, group in TASKS.items()}
    avg = None if None in categories.values() else sum(categories.values()) / 2
    return dict(questions=len(questions), tasks_pct=by_task, RT=categories["RT"], BT=categories["BT"],
                RT_BT=avg, micro_pct=100 * sum(map(sum, tasks.values())) / len(questions))


def timings(rows):
    qa = [a for r in rows for a in r["questions"]]
    latency = np.array([a["response_s"] for a in qa]) * 1000
    frames = sum(r["frames"] for r in rows)
    minutes = sum(r["questions"][-1]["time"] for r in rows) / 60
    write = sum(r["write_s"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    comp = None if rows[0]["compression_s"] is None else sum(r["compression_s"] for r in rows)
    return dict(frames=frames, projected_tokens=196 * frames, prefix_minutes=minutes,
                write_s=write, write_fps=frames / write, write_s_per_video_minute=write / minutes,
                kv_stage_ms_per_frame=1000 * sum(r["kv_s"] for r in rows) / frames,
                compression_ms_per_frame=None if comp is None else 1000 * comp / frames,
                compression_s=comp, option_ms_p50=float(np.median(latency)),
                option_ms_p95=float(np.percentile(latency, 95)),
                read_after_flush_s=sum(a["response_s"] - a["flush_s"] for a in qa),
                cumulative_wall_s=wall, seconds_per_video_minute=wall / minutes,
                peak_allocated_bytes=max(r["peak_bytes"] for r in rows),
                gpus=sorted({r["gpu"] for r in rows}))


def relative_times(results):
    """Ratios of sums over the same prefixes, only on a common GPU model."""
    ratios = {}
    for metric, ref in (("compression_ms_per_frame", "hermes"),
                        ("kv_stage_ms_per_frame", "rekv"),
                        ("seconds_per_video_minute", "rekv"),
                        ("compression_ms_per_frame", "ours"),
                        ("seconds_per_video_minute", "ours")):
        if ref not in results:
            continue
        base = results[ref]["timing"]
        key = f"{metric}_speedup_vs_{ref}"
        ratios[key] = {}
        for method, result in results.items():
            if ref == "ours" and method not in OURS:
                continue
            costs = result["timing"]
            comparable = len(base["gpus"]) == 1 and base["gpus"] == costs["gpus"]
            ratios[key][method] = base[metric] / costs[metric] if comparable and costs[metric] else None
    return ratios


def contrasts(methods):
    pairs = [(m, "rekv") for m in methods if m != "rekv"] if "rekv" in methods else []
    if all(m in methods for m in OURS):
        pairs.append(("ours_recent3", "ours"))
    return pairs


def paired(all_rows, methods, repeats=2000):
    """Same resampled video indices for each method, stratified by RT/BT."""
    rng = np.random.default_rng(42)
    means = {}
    for group, tasks in TASKS.items():
        counts = np.zeros((len(all_rows[methods[0]]), len(tasks), len(methods)+1))
        for j, method in enumerate(methods):
            for i, row in enumerate(all_rows[method]):
                for a in row["questions"]:
                    if a["task"] in tasks:
                        k = tasks.index(a["task"])
                        if j == 0:
                            counts[i, k, -1] += 1
                        counts[i, k, j] += a["prediction"] == a["answer"]
        part = counts[counts[:, :, -1].sum(axis=1) > 0]
        samples = []
        for _ in range(repeats):
            total = part[rng.integers(0, len(part), len(part))].sum(axis=0)
            require((total[:, -1] > 0).all(), "Bootstrap sample missing a task")
            samples.append(100 * np.mean(total[:, :-1] / total[:, -1:], axis=0))
        means[group] = np.asarray(samples)
    means["RT_BT"] = (means["RT"] + means["BT"]) / 2
    return {f"{m}-{ref}": {
        g: np.percentile(a[:, methods.index(m)] - a[:, methods.index(ref)], [2.5, 97.5]).tolist()
        for g, a in means.items()} for m, ref in contrasts(methods)}


def report(run, methods):
    out = dict(config=run.config, evaluated_methods=list(methods), videos=len(run.videos), methods={})
    all_rows = {}
    reference = None
    base_reference = None
    for method in methods:
        rows = [run.read(method, i) for i in range(len(run.videos))]
        all_rows[method] = rows
        qa = [a for row in rows for a in row["questions"]]
        prefixes = [(a["id"], a["frames"], a["last_pts"], a["prefix"]) for a in qa]
        if reference is not None:
            require(prefixes == reference, f"{method}: different frames or question order")
        reference = prefixes
        stats = dict(scores=scores(qa), timing=timings(rows))
        if method in OURS:
            positions = [a["base_positions_sha256"] for a in qa]
            if base_reference is not None:
                require(positions == base_reference, "Ours arms selected different base positions")
            base_reference = positions
            stats["tokens_per_question"] = {
                field: dict(mean=float(np.mean([a[field] for a in qa])), max=max(a[field] for a in qa))
                for field in ("base_tokens", "extra_tokens", "visual_tokens")}
        out["methods"][method] = stats
        print(method, json.dumps(stats, ensure_ascii=False))
    out["relative_times"] = relative_times(out["methods"])
    print("分阶段耗时比", json.dumps(out["relative_times"]))
    if run.full and contrasts(methods):
        out["paired_ci95_pp"] = paired(all_rows, methods)
        for method, ref in contrasts(methods):
            values = out["methods"]
            delta = {g: values[method]["scores"][g] - values[ref]["scores"][g]
                     for g in ("RT", "BT", "RT_BT")}
            values[method][f"delta_vs_{ref}_pp"] = delta
            print(f"{method} - {ref} (pp)", delta, "95% CI", out["paired_ci95_pp"][f"{method}-{ref}"])
    path = run.summary_path(methods)
    save(path, out)
    print("汇总已保存", path)
    return out


def register(run, result, push):
    methods = tuple(result["methods"])
    require(run.full and methods in REPORT_GROUPS, "Only complete 512-video comparisons")
    root = HERE.parents[1]
    docs = ["doc/experiments.md", "doc/assets.md"]
    target = run.summary_path(methods).relative_to(root).as_posix()
    labels = dict(rekv="ReKV", hermes="HERMES", mukv="MuKV", ours="Ours", ours_recent3="Ours + Recent-3")
    names = " / ".join(labels[m] for m in methods)
    if push:
        subprocess.run(["git", "diff", "--cached", "--exit-code", "--quiet"], check=True)
    date = datetime.now(timezone.utc).date().isoformat()
    code = run.config["code"][:10]
    values = " / ".join(f"{r['scores']['RT_BT']:.2f}" for r in result["methods"].values())
    link = f"[{code}](../{target})"
    changes = {}
    for doc in docs:
        path = root / doc
        text = subprocess.check_output(["git", "show", "HEAD:" + doc], encoding="utf8")
        original = text
        current = path.read_text(encoding="utf8")
        if target in text:
            require(current == text, f"Unrelated edits in {doc}")
            continue
        if doc == docs[0]:
            text = text.replace("入口已实现，服务器未运行", "已评测 512 个视频、1,468 题")
            text = text.replace("| 待验证（007） |", "| 见 007 服务器记录 |")
            line = f"- {date} UTC · {run.name} · RT+BT 两类均分（%）{names} 为 {values} · {link}"
            if all(m in methods for m in OURS):
                diff = result["methods"]["ours_recent3"]["delta_vs_ours_pp"]["RT_BT"]
                line += f" · Recent-3 相对 Ours {diff:+.2f} pp"
        else:
            text = text.replace("尚无 007 服务器运行登记。", "已验证范围见下表。")
            line = f"| {run.name} | {names} 复用主模型，实读 OVO-Bench 512 个视频、1,468 题 · {link} |"
        updated = text.rstrip() + "\n" + line + "\n"
        require(current in (original, updated), f"Unrelated edits in {doc}; not staging them")
        changes[path] = updated
    for path, updated in changes.items():
        path.write_text(updated, encoding="utf8")
    if push:
        paths = [*docs, target]
        subprocess.run(["git", "add", "--", *paths], check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths]).returncode:
            subprocess.run(["git", "commit", "-m", f"登记实验 007 {run.name} {names} 评测", "--", *paths], check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], check=True)
