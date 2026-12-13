"""Paired video bootstrap for seed-averaged aging policies."""
import argparse
from datetime import datetime, timezone
import json

import numpy as np

from policies import ANCHORS, BUDGET, METHODS, SEEDS
from protocol import ROOT, Run, save


PAIRS = (("dynamic", "oldest"), ("current", "oldest"), ("previous", "current"),
         ("selected", "previous"), ("dynamic", "previous"), ("previous", "oldest"),
         ("selected", "oldest"), ("dynamic", "selected"))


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
        interval = np.percentile(bootstrap[:, a]-bootstrap[:, b], [2.5, 97.5])
        paired[f"{METHODS[a]}-{METHODS[b]}"] = dict(
            delta_pp=float(accuracy[a]-accuracy[b]),
            ci95_pp=interval.tolist() if n > 1 else None,
            by_seed_pp={str(s): float(pct[i, a]-pct[i, b]) for i, s in enumerate(SEEDS)})
    return dict(videos=n, questions=int(counts.sum()),
                accuracy_pct=dict(zip(METHODS, accuracy.tolist())),
                accuracy_by_seed_pct={str(s): dict(zip(METHODS, pct[i].tolist()))
                                      for i, s in enumerate(SEEDS)}, paired=paired)


def efficiency(records):
    diagnostics = [r["diagnostics"] for r in records]
    calls = sum(d["window_calls"] for d in diagnostics)
    rank_ms = sum(d["rank_seconds"] for d in diagnostics) * 1000 / calls
    results = {}
    for method in METHODS:
        groups = [f"{method}-{s}" for s in SEEDS]
        total = sum(d["selector_seconds"][g] for d in diagnostics for g in groups)
        cpu_ms = total * 1000 / (calls * len(SEEDS))
        results[method] = dict(
            selector_cpu_ms_per_call=cpu_ms,
            selector_plus_rank_ms_per_call=cpu_ms + (0 if method == "oldest" else rank_ms),
            state_payload_bytes=max(d["history_bytes"][g] for d in diagnostics for g in groups))
    return dict(window_calls_including_partial=calls, percentile_ms_per_call=rank_ms,
                by_method=results)


def report(run):
    run.check_config()
    records = [run.read(video) for video in run.videos]
    result = scores(records, run.config)
    blocks = sum(r["diagnostics"]["blocks"] for r in records)
    windows = sum(r["diagnostics"]["complete_windows"] for r in records)
    slots = windows * (BUDGET - ANCHORS) * len(SEEDS)
    changed, coverage = {}, {}
    for method in METHODS:
        total = sum(r["diagnostics"]["sum_unique_extra_cells"][f"{method}-{s}"]
                    for r in records for s in SEEDS)
        coverage[method] = total / (len(SEEDS)*blocks) if blocks else None
        count = sum(r["diagnostics"]["different_from_oldest"][f"{method}-{s}"]
                    for r in records for s in SEEDS)
        changed[method] = 100*count/slots if slots else None
    protocol = dict(run.config)
    protocol.pop("videos")
    summary = dict(protocol=protocol, run_id=run.identity, scores=result, efficiency=efficiency(records),
                   coverage=dict(blocks=blocks, mean_unique_extra_cells=coverage,
                                 complete_windows=windows, changed_vs_oldest_pct=changed),
                   torch=sorted({r["torch"] for r in records}),
                   gpus=sorted({r["gpu"] for r in records}),
                   cumulative_worker_seconds=sum(r["seconds"] for r in records))
    run.result.parent.mkdir(parents=True, exist_ok=True)
    save(run.result, summary)
    print(json.dumps(result, indent=2))
    print("每 16 帧补充位置的平均覆盖数", coverage)
    print("补充位置相对 Oldest 的替换率（%）", changed)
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
    key = "004-" + run.name
    revision = run.config["code"][:10]
    path = run.result.relative_to(ROOT).as_posix()
    acc = " / ".join(f"{result['accuracy_pct'][m]:.2f}" for m in METHODS)
    today = datetime.now(timezone.utc).date().isoformat()
    doc = ROOT / "doc/experiments.md"
    put_row(doc, key, f"| {key} | {today} | 499 / 2495 | {acc} | [{revision}](../{path}) |")
    delta = result["paired"]["dynamic-oldest"]["delta_pp"]
    put_row(doc, "004",
            "| 004 | 用 KeyDiff 标量估计位置的刷新需求，检验动态老化能否改善最久未选策略。 "
            "| StreamingBench 已评测 499/500 个视频，排除 sample_332 | "
            f"[{revision}](../exp/004-keydiff-aging/README.md) | "
            f"[动态老化相对最久未选 {delta:+.2f} pp](../{path}) |")
    put_row(ROOT / "doc/assets.md", key,
            f"| {key} | 复用 001 主模型与 StreamingBench，读取 499 个视频，"
            f"排除 sample_332，版本见[汇总](../{path}) |")


def status(run):
    missing = [v for v in run.videos if not run.path(v).is_file()]
    errors = [v for v in missing if run.path(v).with_suffix(".error").is_file()]
    print(run.out)
    print(f"已写入 {len(run.videos)-len(missing)}/{len(run.videos)}，剩余 {len(missing)}，"
          f"其中有失败记录 {len(errors)}")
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
