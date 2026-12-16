"""Independent execution and scoped submission for experiment 011."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
import subprocess

import upstream
from plan011 import HERE, METHOD, FluxRun, require


def status(run):
    counts = Counter()
    errors = questions = 0
    for i in range(len(run.videos)):
        path = run.file(i)
        errors += int(path.with_suffix(".error").exists())
        if path.is_file():
            row = run.read(METHOD, i)
            counts[f"GPU {row['gpu_index']} {row['gpu_class']}"] += 1
            questions += row["single_readouts"]
    print(f"011 FluxMem {sum(counts.values())}/{len(run.videos)} videos, "
          f"{questions}/{sum(len(run.items[v]) for v in run.videos)} questions, errors={errors}", dict(counts))
    print("Report:", run.target if run.target.is_file() else "pending")


def register(run, result, push):
    require(run.full and result["videos"] == 512 and result["scores"]["questions"] == 1468,
            "Only complete 011 runs can be submitted")
    root = HERE.parents[1]
    files = [p.relative_to(root).as_posix() for p in (run.target, run.target.with_suffix(".csv"))]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    t = result["timing"]
    changes = {}
    for name in docs:
        path = root / name
        original = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=root, encoding="utf8")
        text = original
        if files[0] not in text:
            if name == docs[0]:
                text = text.replace("| 011 入口已实现，服务器未运行 |", "| 已独立测量 512 个视频、1,468 题 |")
                text = text.replace("| 待验证（011） |", "| 见 011 服务器记录 |")
                line = (f"- {date} UTC · {run.name} · FluxMem（OneVision 移植）两类均分 "
                        f"{result['scores']['RT_BT']:.2f}% · 压缩 {t['compression_ms_per_frame']:.3f} ms/帧 · "
                        f"写入 {t['write_fps']:.2f} FPS · 端到端 {t['seconds_per_video_minute']:.3f} s/分钟视频 · {link}")
            else:
                line = f"| 011-{run.name} | FluxMem {upstream.REVISION[:10]} · 主模型和 OVO 原视频，512 视频、1,468 题 · {link} |"
            text = text.rstrip() + "\n" + line + "\n"
        require(path.read_text(encoding="utf8") in (original, text), f"Unrelated edits in {name}")
        changes[path] = text
    if push:
        subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root, check=True)
    for path, text in changes.items():
        path.write_text(text, encoding="utf8")
    if push:
        paths = docs + files
        subprocess.run(["git", "add", "--", *paths], cwd=root, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=root).returncode:
            subprocess.run(["git", "commit", "-m", f"登记实验 011 FluxMem 同骨干独立测速 {run.name}",
                            "--", *paths], cwd=root, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "devices", "status", "run", "worker", "report",
                                           "register", "submit", "run-submit"])
    parser.add_argument("revision")
    args = parser.parse_args()
    action = args.action
    if action == "devices":
        from schedule import candidates
        candidates()
        return
    limit = os.getenv("LIMIT_VIDEOS")
    run = FluxRun(args.revision, int(limit) if limit else None)
    print(run.root, flush=True)
    if action in ("register", "submit", "run-submit"):
        require(run.full, "Limited runs cannot be submitted")
    if action == "status":
        status(run)
        return
    launch = action in ("run", "run-submit")
    run.initialize(create=launch or action == "prepare")
    if action == "prepare" or (launch and run.missing()):
        upstream.prepare()
    if action == "prepare":
        return
    if action == "worker":
        from execute011 import worker
        worker(run)
        return
    if launch:
        from execute011 import dispatch
        dispatch(run)
    from results011 import summarize
    result = summarize(run)
    if action in ("register", "submit", "run-submit"):
        register(run, result, action != "register")


if __name__ == "__main__":
    main()
