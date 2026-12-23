"""Controller. Pilot and full measurements never use the same checkpoint paths."""
import argparse
from datetime import datetime, timezone
import subprocess

from plan024 import METHODS, NQUESTIONS, ROOT, Study, require
from report024 import summarize


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,encoding="utf8")


def submit(run,result):
    require(not run.pilot and result["questions"]==NQUESTIONS and set(result["table"])==set(METHODS),
            "Incomplete 024")
    docs = ["doc/experiments.md","doc/assets.md"]
    files = [p.relative_to(ROOT).as_posix() for p in (run.target,run.target.with_suffix(".csv"))]
    link = f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    date = datetime.now(timezone.utc).date().isoformat()
    scores = "、".join(f"{m} {result['table'][m]['scores']['RT_BT']:.2f}%" for m in METHODS)
    note = f"- {date} UTC · {run.name} · 512 段视频、1,468 题。RT/BT 均分为 {scores}。{link}"
    asset = f"| {run.name} | Qwen2.5-VL-7B-Instruct cc594898，OVO 71,688 帧。逐视频记录在 assets/runs/024 · {link} |"
    git("diff","--cached","--quiet")
    edits = {}
    for doc,line in zip(docs,(note,asset)):
        path = ROOT/doc
        old = git("show","HEAD:"+doc)
        text = old
        if files[0] not in old:
            if doc == docs[0]:
                text = text.replace("| 待运行 | [协议与入口](../exp/024-qwen-ovo/README.md) | 等待三组结果 |",
                                    "| 三组已完成 | [协议与入口](../exp/024-qwen-ovo/README.md) | 见 024 服务器记录 |")
                end = text.find("\n## ",text.index("## 024 "))
                if end<0:
                    end = len(text)
                text = text[:end].rstrip()+"\n"+line+"\n"+text[end:]
            else:
                text = text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (old,text),f"Unrelated edits in {doc}")
        edits[path] = text
    for p,text in edits.items():
        p.write_text(text,encoding="utf8")
    git("add","--",*docs,*files)
    if git("diff","--cached","--name-only","--",*docs,*files):
        git("commit","-m","登记 024 Qwen 两帧网格 OVO 三方法 "+run.name,"--",*docs,*files)
    git("push","origin","HEAD:main")
    require(git("ls-remote","origin","refs/heads/main").split()[0]==git("rev-parse","HEAD").strip(),
            "Remote commit not confirmed")
    print("024 submitted",git("rev-parse","HEAD").strip())


def status(code):
    for small in (True,False):
        run = Study(code,small)
        print(run.root)
        for method in METHODS:
            errors = list((run.root/method).glob("*.error"))
            print(f"{method}: {len(run.indices)-len(run.missing(method))}/{len(run.indices)} videos, errors={len(errors)}")
        print("summary:", run.target if run.target.exists() else "pending")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","pilot","run","run-submit","report","status","submit","worker"))
    parser.add_argument("revision")
    parser.add_argument("method",choices=METHODS,nargs="?")
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    if args.action=="status":
        return status(args.revision)
    if args.action=="worker":
        from execute024 import worker
        return worker(Study(args.revision,args.pilot),args.method)
    import fcntl
    run = Study(args.revision)
    run.root.mkdir(parents=True,exist_ok=True)
    with (run.root/".launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        start = args.action in ("prepare","pilot","run","run-submit")
        run.initialize(create=start)
        print("024 verified against 014:",run.verification)
        if args.action=="prepare":
            return
        if start:
            from execute024 import dispatch
            pilot = Study(args.revision,True)
            pilot.initialize(create=True)
            dispatch(pilot)
            summarize(pilot)
            if args.action=="pilot":
                return
            dispatch(run)
        result = summarize(run)
        if args.action in ("submit","run-submit"):
            submit(run,result)


if __name__=="__main__":
    main()
