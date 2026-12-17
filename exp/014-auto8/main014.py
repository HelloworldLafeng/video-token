"""One full validation followed by five independent benchmark passes."""
import argparse
from datetime import datetime, timezone
import subprocess
import time

from plan014 import HERE, LABEL, METHODS, NQUESTIONS, NVIDEOS, OURS, Run, require
from verify014 import build, read_check, verify


def status(run):
    versions = build()
    done = errors = 0
    for i in range(NVIDEOS):
        errors += int(run.check_path(i).with_suffix(".error").exists())
        try:
            read_check(run, i, versions)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            continue
        done += 1
    print(f"014 validation: {done}/{NVIDEOS}, errors={errors}")
    for method in METHODS:
        paths = [run.path(method, i) for i in range(NVIDEOS)]
        print(f"{LABEL[method]}: {sum(p.is_file() for p in paths)}/{NVIDEOS}, "
              f"errors={sum(p.with_suffix('.error').is_file() for p in paths)}")
    print("Report:", run.target if run.target.is_file() else "pending")


def register(run, result, push):
    require(run.full and result["verification"]["videos"] == NVIDEOS and set(result["table"]) == set(METHODS)
            and all(x["scores"]["questions"] == NQUESTIONS for x in result["table"].values()),
            "Only complete 014 runs can be submitted")
    root = HERE.parents[1]
    files = [p.relative_to(root).as_posix() for p in (run.target, run.target.with_suffix(".csv"))]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    ours = result["table"][OURS]
    t = ours["timing"]
    gains = " / ".join(f"{result['speedups'][m]['ratios']['seconds_per_video_minute']:.3f}×"
                       for m in METHODS if m != OURS)
    changes = {}
    for name in docs:
        path = root / name
        original = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=root, encoding="utf8")
        text = original
        if files[0] not in text:
            if name == docs[0]:
                text = text.replace("| 014 入口已实现，服务器未运行 |", "| 已通过全量验证并完成五方法测速 |")
                text = text.replace("| 待验证（014） |", "| 见 014 服务器记录 |")
                line = (f"- {date} UTC · {run.name} · AUTO-8 全量通过 · Ours 两类均分 "
                        f"{ours['scores']['RT_BT']:.2f}% · 端到端 {t['seconds_per_video_minute']:.3f} s/分钟视频 · "
                        f"相对 ReKV / HERMES / MuKV / FluxMem 的端到端加速依次为 {gains} · {link}")
            else:
                line = f"| 014-{run.name} | 512 视频，71,688 帧逐帧核验通过，五方法各 1,468 题 · {link} |"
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
            subprocess.run(["git", "commit", "-m", f"登记实验 014 AUTO-8 全量核验及五方法测速 {run.name}",
                            "--", *paths], cwd=root, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=root, check=True)


def execute(run, action):
    if action in ("verify", "run", "run-submit"):
        verify(run)
        if action == "verify":
            return
        from execute014 import dispatch, prepare_sources
        if any(run.missing(m) for m in METHODS):
            prepare_sources()
            dispatch(run)
    from report014 import summarize
    result = summarize(run)
    if action in ("register", "submit", "run-submit"):
        register(run, result, action != "register")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "devices", "verify", "run", "run-submit", "worker",
                                           "status", "report", "register", "submit"])
    parser.add_argument("revision")
    parser.add_argument("method", nargs="?", choices=METHODS)
    args = parser.parse_args()
    if args.action == "devices":
        from schedule import candidates
        from execute014 import MIN_FREE
        jobs, snapshots = candidates()
        print("014 eligible:", [j["index"] for j in jobs if all(s[j["index"]]["free"] >= MIN_FREE for s in snapshots)])
        return
    run = Run(args.revision)
    print(run.root, flush=True)
    if args.action == "status":
        return status(run)
    if args.action == "prepare":
        from execute014 import prepare_sources
        return prepare_sources()
    run.initialize(create=args.action in ("verify", "run", "run-submit"))
    if args.action == "worker":
        from execute014 import worker
        return worker(run, args.method)
    import fcntl
    with (run.root/".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("014 is already active in this directory")
        start = time.monotonic()
        execute(run, args.action)
        print(f"014 {args.action} finished in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
