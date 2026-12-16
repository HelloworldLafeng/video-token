"""010 server commands. Status is read-only, including the early ASI summary."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import subprocess

from design import ARMS, Experiment, HERE, require


def status(run):
    workers = Counter()
    hits = Counter()
    count = errors = 0
    for i in range(len(run.videos)):
        path = run.file(i)
        errors += int(path.with_suffix(".error").exists())
        if not path.is_file():
            continue
        row = json.loads(path.read_text(encoding="utf8"))
        workers[row["worker"]] += 1
        if i in run.asi:
            for q in row["questions"]:
                if q["task"] != "ASI":
                    continue
                count += 1
                for k in ARMS:
                    hits[k] += q["variants"][k]["prediction"] == q["answer"]
    print(f"010 E/F/G: {sum(workers.values())}/{len(run.videos)}, errors={errors}", dict(workers))
    print(f"ASI 已完成 {count} 题，E/F/G 命中", dict(hits))
    if run.full and count == 148:
        old = round(run.reference["scores"]["tasks_pct"]["ASI"]*148/100)
        print("完整 ASI 对照 D", old, "各组净增", {k: hits[k]-old for k in ARMS})


def register(run, result, push):
    require(run.full and result["videos"] == 512, "Cannot submit a subset")
    root = HERE.parents[1]
    target = run.target.relative_to(root).as_posix()
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{run.config['code'][:10]}](../{target})"
    values = " / ".join(f"{result['arms'][arm]['scores']['RT_BT']:.2f}" for arm in "DEFG")
    changes = {}
    for doc in docs:
        path = root / doc
        original = subprocess.check_output(["git", "show", "HEAD:" + doc], cwd=root, encoding="utf8")
        text = original
        if target not in text:
            if doc == docs[0]:
                text = text.replace("| 010 入口已实现，服务器未运行 |", "| 已评测 512 个视频、1,468 题 |")
                text = text.replace("| 待验证（010） |", "| 见 010 服务器记录 |")
                line = (f"- {date} UTC · {run.name} · D/E/F/G 两类均分（%）为 {values} · "
                        f"D 来源 {result['baseline_source']} · {link}")
            else:
                line = f"| 010-{run.name} | 复用主模型和 OVO 视频，512 个视频、1,468 题 · {link} |"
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
            subprocess.run(["git", "commit", "-m", f"登记实验 010 {run.name} 三项独立对照", "--", *paths],
                           cwd=root, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "devices", "run", "worker", "status",
                                           "report", "register", "submit"])
    parser.add_argument("revision")
    args = parser.parse_args()
    if args.action == "devices":
        from dispatch import candidates, plan
        jobs, _ = candidates()
        print(plan(jobs, int(os.getenv("IDLE_COPIES", "2"))))
        return
    limit = os.getenv("LIMIT_VIDEOS")
    run = Experiment(args.revision, int(limit) if limit else None)
    print(run.root, flush=True)
    if args.action in ("register", "submit"):
        require(run.full, "Smoke results cannot be submitted")
    if args.action == "status":
        status(run)
        return
    run.initialize(create=args.action in ("prepare", "run"))
    if args.action == "prepare":
        return
    if args.action == "worker":
        from execute import worker
        worker(run)
        return
    if args.action == "run":
        from dispatch import dispatch
        dispatch(run)
    from analysis010 import summarize
    result = summarize(run)
    if args.action in ("register", "submit"):
        register(run, result, args.action == "submit")


if __name__ == "__main__":
    main()
