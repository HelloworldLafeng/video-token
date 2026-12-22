"""Checkpoint either batch and verify publication before allowing any release."""
import argparse
import os
import subprocess

import requests

from plan023 import DATA, ROOT, TASKS, Run, dl, require
from assets023 import cache, cached_roster, describe_roster, ensure_model, fetch_batch, get_inputs, release_files
from report023 import archive, combine, outputs, read_archive, summary_files


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf8").strip()


def published(paths):
    # Check content as well as the ref. A successful local commit alone never unlocks deletion.
    git("ls-files", "--error-unmatch", "--", *paths)
    git("diff", "--quiet", "HEAD", "--", *paths)
    upstream = git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]
    require(upstream == git("rev-parse", "HEAD"), "Remote main does not confirm local HEAD. Keeping files.")


def register(run, result, summary=None):
    files = outputs(run)
    if summary:
        files += summary_files(run)
    paths = [f.relative_to(ROOT).as_posix() for f in files]
    docs = ["doc/experiments.md", "doc/assets.md"]
    label = f"{run.name}-{run.batch}"
    when = result["date"]
    total = sum(len(r["questions"]) for r in result["videos"])
    note = (f"- {when} UTC · {label} · {len(result['videos'])} 段去重视频、{total} 题，每题三组均完成。"
            f"[逐题结果](../{paths[0]}) · [稀疏位置](../{paths[1]})")
    if summary:
        macro = summary["macro"]["methods"]
        note += (f" · 七项等权均分为完整 {macro['full']['accuracy']:.2f}%、仅三帧 "
                 f"{macro['recent3']['accuracy']:.2f}%、仅稀疏 {macro['sparse']['accuracy']:.2f}%。"
                 f"[总表](../{paths[-1]}) · [同题比较](../{paths[-2]})")
    asset = (f"| {label} | 已读取 MLVU-Dev 06ddc388 的 {total} 题，{len(result['videos'])} 个视频内容。"
             f"视频按批周转，不保证常驻。[核验结果](../{paths[0]}) |")
    git("diff", "--cached", "--quiet")
    edits = {}
    for name, line in zip(docs, (note, asset)):
        text = git("show", "HEAD:"+name)
        if label not in text:
            if name == docs[0]:
                state = "七项已完成" if summary else "第一批已核验"
                text = text.replace("| 待运行 | [分批运行与核验]", f"| {state} | [分批运行与核验]")
                if summary:
                    text = text.replace("| 第一批已核验 | [分批运行与核验]", "| 七项已完成 | [分批运行与核验]")
                text = text.replace("等待两批逐题记录", "见 023 服务器记录")
            text += "\n"+line
        else:
            require(line in text, "Existing registration differs from checked output")
        path = ROOT/name
        require(path.read_text(encoding="utf8").strip() in (git("show", "HEAD:"+name), text),
                f"Unrelated edit in {name}")
        edits[path] = text+"\n"
    for path, text in edits.items():
        path.write_text(text, encoding="utf8")
    git("add", "--", *docs, *paths)
    if git("diff", "--cached", "--name-only"):
        git("commit", "-m", "登记 023 MLVU 三组读出 "+label, "--", *docs, *paths)
    git("push", "origin", "HEAD:main")
    published(paths)
    print("023 published", label, git("rev-parse", "HEAD"))


def release(run, groups, rows):
    files = outputs(run)
    if run.batch == "b":
        a = Run(run.cfg["code"], "a")
        first = read_archive(a, groups["a"])
        second = read_archive(run, groups["b"])
        require(first["config"] == second["config"], "Different protocols")
        files += outputs(a) + summary_files(run)
    else:
        read_archive(run, groups["a"])
    published([p.relative_to(ROOT).as_posix() for p in files])
    release_files(run, rows)


def pipeline(runs, args):
    endpoint = (os.getenv("HF_ENDPOINT") or (ROOT/"scripts/hf-endpoint").read_text().strip()).rstrip("/")
    print("023", runs["a"].name, "data", DATA, "mode", args.action)
    reserve = int(os.getenv("MLVU_RESERVE_GIB", "40"))*dl.GIB
    rate = int(os.getenv("MLVU_MIB_S", "8"))*dl.MIB
    require(reserve >= 0 and rate >= 0, "Invalid disk reserve or bandwidth")
    with requests.Session() as session:
        if args.action.startswith("release-"):
            require(cache().is_file(), "Missing manifest")
            return release(runs[args.action[-1]], cached_roster(), dl.manifest(None, None, cache(), False))
        rows, groups = get_inputs(session, endpoint, reserve)
        if args.action == "prepare":
            return
        first = None
        for batch, run in runs.items():
            run.root.mkdir(parents=True, exist_ok=True)
            roster = groups[batch]
            if outputs(run)[0].exists():
                result = read_archive(run, roster)
            else:
                if not all(run.checkpoint(k).exists() for k in roster):
                    ensure_model()
                    fetch_batch(run, rows, session, endpoint, reserve, rate)
                    from execute023 import dispatch
                    dispatch(run, roster)
                result = archive(run, roster)
            if batch == "a":
                first = result
                register(run, result)
                if args.release_a:
                    release(run, groups, rows)
                if args.action == "batch-a":
                    return
            else:
                summary = combine(run, first, result)
                register(run, result, summary)
        print("023 submitted. Batch B remains on disk.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "batch-a", "prepare", "worker", "status", "report",
                                           "release-a", "release-b"])
    parser.add_argument("revision")
    parser.add_argument("batch", choices=["a","b"], nargs="?")
    parser.add_argument("--release-a", action="store_true")
    args = parser.parse_args()
    runs = {b:Run(args.revision, b) for b in ("a","b")}
    if args.action == "status":
        ready = cache().is_file() and all((DATA/"MLVU/json"/(t+".json")).is_file() for t in TASKS)
        roster = cached_roster() if ready else None
        if roster:
            describe_roster(roster)
        for batch, run in runs.items():
            folder = run.root/"videos"
            total = len(roster[batch]) if roster else "?"
            print(f"023 {batch} videos {len(list(folder.glob('*.json')))}/{total}, "
                  f"errors {len(list(folder.glob('*.error')))}, archive {all(p.exists() for p in outputs(run))}")
        return
    if args.action == "report":
        return combine(runs["b"], *(read_archive(x) for x in runs.values()))
    if args.action == "worker":
        from execute023 import worker
        return worker(runs[args.batch], cached_roster()[args.batch])
    import fcntl
    require(git("branch", "--show-current") == "main", "Expected branch main")
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline(runs, args)


if __name__ == "__main__":
    main()
