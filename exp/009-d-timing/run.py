"""Server entry point for independent D-only profiling and report submission."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import subprocess

from timing_run import HERE, TimingRun, require


def status(run):
    counts = Counter()
    errors = 0
    for i in range(len(run.videos)):
        path = run.file(i)
        errors += int(path.with_suffix(".error").exists())
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf8"))
            counts[f"GPU {row['gpu_index']} {row['gpu_class']}"] += 1
    done = sum(counts.values())
    print(f"009 D {done}/{len(run.videos)}, pending={len(run.videos)-done}, errors={errors}")
    print(dict(counts))


def register(run, result, push):
    from metrics import csv_path
    require(run.full and result["videos"] == 512, "Only the complete run can be submitted")
    root = HERE.parents[1]
    files = [p.relative_to(root).as_posix() for p in (run.target, csv_path(run))]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    t = result["timing"]
    score = result["scores"]["RT_BT"]
    edits = {}
    for doc in docs:
        path = root / doc
        original = subprocess.check_output(["git", "show", "HEAD:" + doc], cwd=root, encoding="utf8")
        text = original
        if files[0] not in text:
            if doc == docs[0]:
                text = text.replace("| 009 入口已实现，服务器未运行 |", "| 已独立测量 512 个视频、1,468 题 |")
                text = text.replace("| 待验证（009） |", "| 见 009 服务器记录 |")
                line = (f"- {date} UTC · {run.name} · D 两类均分 {score:.2f}% · "
                        f"压缩 {t['compression_ms_per_frame']:.3f} ms/帧 · 写入 {t['write_fps']:.2f} FPS · "
                        f"端到端 {t['seconds_per_video_minute']:.3f} s/分钟视频 · {link}")
            else:
                line = f"| 009-{run.name} | 复用 008 D 模型与 OVO 原视频，512 个视频、1,468 题 · {link} |"
            text = text.rstrip() + "\n" + line + "\n"
        require(path.read_text(encoding="utf8") in (original, text), f"Unrelated edits in {doc}")
        edits[path] = text
    if push:
        subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root, check=True)
    for path, text in edits.items():
        path.write_text(text, encoding="utf8")
    if push:
        paths = docs + files
        subprocess.run(["git", "add", "--", *paths], cwd=root, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=root).returncode:
            subprocess.run(["git", "commit", "-m", f"登记实验 009 D 独立测速 {run.name}",
                            "--", *paths], cwd=root, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "devices", "run", "worker", "status", "report",
                                            "register", "submit"])
    parser.add_argument("revision")
    args = parser.parse_args()
    if args.action == "devices":
        from schedule import candidates
        print(candidates())
        return
    limit = os.getenv("LIMIT_VIDEOS")
    run = TimingRun(args.revision, int(limit) if limit else None)
    print(run.root, flush=True)
    if args.action in ("register", "submit"):
        require(run.full, "Smoke results cannot be registered or submitted")
    if args.action == "status":
        status(run)
        return
    run.initialize(create=args.action in ("prepare", "run"))
    if args.action == "prepare":
        return
    if args.action == "worker":
        from worker import worker
        worker(run)
        return
    if args.action == "run":
        from schedule import dispatch
        dispatch(run)
    from metrics import summarize
    result = summarize(run)
    if args.action in ("register", "submit"):
        register(run, result, args.action == "submit")


if __name__ == "__main__":
    main()
