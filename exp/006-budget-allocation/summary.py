"""Paired video bootstrap for seed-averaged budget strategies with the same Oldest rule."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os

import numpy as np

from policies import ARMS, BUDGET, METHODS, SEEDS, SOURCES
from protocol import ROOT, Run, save


PRIMARY = (("time_time", "uniform_time"), ("time_time", "key_time"), ("time_time", "key_key"))
PAIRS = PRIMARY + (("uniform_key", "key_key"), ("uniform_time", "key_time"),
                   ("key_time", "key_key"), ("uniform_time", "uniform_key"))


def scores(records, config):
    # Axes are video, seed, method. Resample videos, never seed-question copies.
    counts = np.array([len(r["questions"]) for r in records])
    hits = np.array([[[sum(q["predictions"][f"{method}-{seed}"] == q["answer"]
                           for q in r["questions"]) for method in METHODS] for seed in SEEDS]
                     for r in records])
    pct = hits.sum(axis=0) * 100 / counts.sum()
    accuracy = pct.mean(axis=0)
    n = len(records)
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = rng.multinomial(n, np.full(n, 1/n), size=config["bootstrap_replicates"])
    bootstrap = (draws @ hits.mean(axis=1)) * 100 / (draws @ counts)[:, None]
    paired = {}
    for left, right in PAIRS:
        a, b = METHODS.index(left), METHODS.index(right)
        diff = bootstrap[:, a]-bootstrap[:, b]
        interval = np.percentile(diff, [2.5, 97.5])
        paired[f"{METHODS[a]}-{METHODS[b]}"] = dict(
            delta_pp=float(accuracy[a]-accuracy[b]),
            ci95_pp=interval.tolist() if n > 1 else None,
            by_seed_pp={str(s): float(pct[i, a]-pct[i, b]) for i, s in enumerate(SEEDS)})
        if (left, right) in PRIMARY:
            tail = 2.5/len(PRIMARY)
            adjusted = np.percentile(diff, [tail, 100-tail])
            paired[f"{left}-{right}"]["bonferroni_ci_pp"] = adjusted.tolist() if n > 1 else None
    return dict(videos=n, questions=int(counts.sum()), primary_interval_pct=100-5/len(PRIMARY),
                accuracy_pct=dict(zip(METHODS, accuracy.tolist())),
                accuracy_by_seed_pct={str(s): dict(zip(METHODS, pct[i].tolist()))
                                      for i, s in enumerate(SEEDS)}, paired=paired)


def efficiency(records):
    diagnostics = [r["diagnostics"] for r in records]
    calls = sum(d["window_calls"] for d in diagnostics)
    results = {}
    for m in METHODS:
        budget, score = ARMS[m]
        sources = set((budget, score)) - {"uniform"}
        # Sum each required stage once, even when ranking and quotas use the same map.
        key_ms, time_ms = [sum(d["map_seconds"][s] for d in diagnostics)*1000/calls
                           if s in sources else 0.0 for s in ("key", "time")]
        quota_ms = sum(d["quota_seconds"][budget] for d in diagnostics)*1000/calls
        anchor_ms = sum(d["anchor_seconds"][m] for d in diagnostics)*1000/calls
        oldest_ms = sum(d["oldest_seconds"][f"{m}-{s}"] for d in diagnostics
                        for s in SEEDS)*1000/(calls*len(SEEDS))
        results[m] = dict(key_prefill_and_score_ms=key_ms, temporal_ms=time_ms,
                          quota_ms=quota_ms, anchor_ranking_ms=anchor_ms, oldest_ms=oldest_ms,
                          selector_ms_per_call=key_ms+time_ms+quota_ms+anchor_ms+oldest_ms,
                          state_payload_bytes=max(d["state_bytes"][m] for d in diagnostics))
    return dict(window_calls_including_partial=calls, by_method=results)


def coverage(records):
    ds = [r["diagnostics"] for r in records]
    blocks = sum(d["blocks"] for d in ds)
    windows = sum(d["complete_windows"] for d in ds)
    unique, distribution = {}, {}
    for m in METHODS:
        total = sum(d["sum_unique_extra_cells"][f"{m}-{s}"] for d in ds for s in SEEDS)
        unique[m] = total / (len(SEEDS)*blocks) if blocks else None
    for source in SOURCES:
        means = np.sum([d["quota_by_frame"][source] for d in ds], axis=0)
        part_stats = {}
        for part, slots in zip(("anchors", "extras", "total"), (*means, means.sum(axis=0))):
            counts = np.sum([d["quota_hist"][source][part] for d in ds], axis=0)
            if not windows:
                part_stats[part] = None
                continue
            weights = counts / counts.sum()
            x = np.arange(BUDGET+1)
            part_stats[part] = dict(
                mean_by_frame=(slots/windows).tolist(), zero_pct=float(weights[0]*100),
                std=float(np.sqrt(weights @ (x - (weights @ x))**2)), histogram=counts.tolist())
        distribution[source] = part_stats
    return dict(blocks=blocks, mean_unique_extra_cells=unique, complete_windows=windows,
                frame_budgets=distribution)


def report(run):
    run.check_config()
    records = [run.read(video) for video in run.videos]
    result = scores(records, run.config)
    protocol = dict(run.config)
    protocol.pop("videos")
    summary = dict(protocol=protocol, run_id=run.identity, scores=result, efficiency=efficiency(records),
                   coverage=coverage(records),
                   videos_by_worker=dict(Counter(r["worker"] for r in records)),
                   max_cuda_allocated_bytes=max(r["peak_allocated"] for r in records),
                   max_cuda_reserved_bytes=max(r["peak_reserved"] for r in records),
                   torch=sorted({r["torch"] for r in records}),
                   gpus=sorted({r["gpu"] for r in records}),
                   cumulative_worker_seconds=sum(r["seconds"] for r in records))
    # Include the optional isolated benchmark only when explicitly requested.
    count = os.getenv("PROFILE_VIDEOS")
    if run.full and run.result.is_file():
        existing = json.loads(run.result.read_text())
        if existing.get("run_id") == run.identity and "isolated_profile" in existing:
            summary["isolated_profile"] = existing["isolated_profile"]
    if count and run.full:
        profile_run = Run(run.config["code"], int(count))
        path = run.out.parent / ("profile-" + profile_run.name) / "profile.json"
        if path.is_file():
            profile = json.loads(path.read_text())
            if (profile["code"] != run.config["code"] or profile["videos"] != profile_run.videos
                    or set(profile["summary"]) != set(METHODS)):
                raise ValueError("Profile configuration mismatch")
            summary["isolated_profile"] = {k: v for k, v in profile.items() if k != "rows"}
        else:
            print(f"No isolated benchmark at {path}, continuing without it")
    run.result.parent.mkdir(parents=True, exist_ok=True)
    save(run.result, summary)
    print(json.dumps(result, indent=2))
    print("完整窗口逐帧总名额统计（均值、标准差、空帧比例）")
    for source, data in summary["coverage"]["frame_budgets"].items():
        if data["total"]:
            print(source, {k: v for k, v in data["total"].items() if k != "histogram"})
    print("各进程完成视频", summary["videos_by_worker"])
    print(json.dumps(summary["efficiency"], indent=2))
    print("汇总已保存", run.result)
    return result


def put_row(path, key, row):
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {key} |"):
            lines[i] = row
            break
    else:
        lines.append(row)
    path.write_text("\n".join(lines) + "\n")


def register(run, result):
    if not run.full or (result["videos"], result["questions"]) != (499, 2495):
        raise SystemExit("仅允许登记 499 个视频的完整有效集")
    key = "006-" + run.name
    revision = run.config["code"][:10]
    path = run.result.relative_to(ROOT).as_posix()
    acc = " / ".join(f"{result['accuracy_pct'][m]:.2f}" for m in METHODS)
    today = datetime.now(timezone.utc).date().isoformat()
    doc = ROOT / "doc/experiments.md"
    put_row(doc, key, f"| {key} | {today} | 499 / 2495 | {acc} | [{revision}](../{path}) |")
    values = " / ".join(f"{result['paired'][a+'-'+b]['delta_pp']:+.2f}" for a,b in PRIMARY)
    put_row(doc, "006",
            "| 006 | 固定 Oldest，比较 KeyDiff、均匀和全局时间差异三种逐帧预算。 "
            "| StreamingBench 已评测 499/500 个视频，排除 sample_332 | "
            f"[{revision}](../exp/006-budget-allocation/README.md) | "
            f"[E 相对 D / B / A {values} pp](../{path}) |")
    put_row(ROOT / "doc/assets.md", key,
            f"| {key} | 复用 001 主模型与 StreamingBench，读取 499 个视频，"
            f"排除 sample_332，版本见[汇总](../{path}) |")


def status(run):
    missing = [v for v in run.videos if not run.path(v).is_file()]
    errors = [v for v in missing if run.path(v).with_suffix(".error").is_file()]
    print(run.out)
    print(f"已写入 {len(run.videos)-len(missing)}/{len(run.videos)}，剩余 {len(missing)}，"
          f"其中有失败记录 {len(errors)}")
    if len(missing) < len(run.videos):
        workers = Counter()
        for v in run.videos:
            if run.path(v).is_file():
                try:
                    workers[json.loads(run.path(v).read_text())["worker"]] += 1
                except (KeyError, ValueError):
                    print("需核查记录", run.path(v))
        print("已完成视频数（各进程）", dict(sorted(workers.items())))
    if errors:
        print("查看对应的 sample_*.error 文件：", errors[:10])
    if not missing:
        print("已生成汇总" if run.result.exists() else "全部视频已写入，等待汇总校验")
    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("init", "status", "report", "register"))
    parser.add_argument("revision")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run = Run(args.revision, args.limit)
    if args.action == "init":
        run.initialize()
    elif args.action == "status":
        status(run)
    else:
        if status(run):
            raise SystemExit("缺少计划内结果，未汇总。检查错误后重跑同一命令续跑。")
        result = report(run)
        if args.action == "register":
            register(run, result)


if __name__ == "__main__":
    main()
