"""Separate, restartable EPM audit. Never overwrite the three 024 methods."""
import argparse
import os
import sys
import subprocess
import traceback
from datetime import datetime, timezone

from plan025 import Audit, METHOD, HERE, ROOT, require, save
from execute024 import MIN_FREE, YieldGPU, load, candidates, measure
from report025 import summarize


def worker(run):
    import fcntl
    import torch
    from trace025 import Trace
    job=dict(index=os.environ["GPU_INDEX"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],tier=os.environ["GPU_TIER"])
    run.initialize()
    backend=None
    try:
        with torch.inference_mode():
            for i in sorted(run.indices,key=lambda j:-run.expected[j]):
                path=run.path(METHOD,i)
                if path.exists():
                    continue
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.exists():
                        continue
                    if backend is None:
                        base,monitor=load(run,"vaster",job)
                        backend=Trace(base,run.config["dense_chunk"])
                    error=path.with_suffix(".error")
                    try:
                        row=measure(run,METHOD,i,job,backend,monitor)
                        save(path,row)
                        error.unlink(missing_ok=True)
                        print("025 saved",i,len(row["questions"]),"questions")
                    except Exception:
                        error.write_text(traceback.format_exc(),encoding="utf8")
                        raise
    except (YieldGPU,torch.cuda.OutOfMemoryError) as exc:
        print("Releasing GPU",exc)
        raise SystemExit(75)


def dispatch(run):
    (run.root/METHOD).mkdir(exist_ok=True)
    cap=min(int(os.environ.get("MAX_GPUS","4")),max(1,len(os.sched_getaffinity(0))//8))
    require(cap>0,"Invalid GPU limit")
    for attempt in range(2):
        pending=run.missing(METHOD)
        if not pending:
            return
        jobs,snapshots=candidates()
        jobs=[j for j in jobs if all(s[j["index"]]["free"]>=MIN_FREE for s in snapshots)]
        require(jobs,"No eligible A100 with 29 GiB free, resume later")
        if attempt and any(j["tier"]=="idle" for j in jobs):
            jobs=[j for j in jobs if j["tier"]=="idle"]
        children={}
        for job in jobs[:min(cap,len(pending))]:
            i=job["index"]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=job["uuid"],GPU_TIER=job["tier"],GPU_INDEX=i)
            cmd=[sys.executable,"-u",str(HERE/"main025.py"),"worker",run.config["code"]]
            log=run.root/f"gpu-{i}.log"
            with log.open("a") as stream:
                children[i]=subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
            print("025 GPU",i,"PID",children[i].pid,log)
        for i,p in children.items():
            if p.wait():
                print((run.root/f"gpu-{i}.log").read_text(encoding="utf8",errors="replace")[-1700:])
        print("025 remaining",len(run.missing(METHOD)))
    require(not run.missing(METHOD),f"Incomplete audit. See {run.root}")


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,encoding="utf8")


def submit(run,result):
    require(result["questions"]==389 and result["epm"]==297 and result["videos"]==70,
            "Unfinished audit")
    docs=["doc/experiments.md","doc/assets.md"]
    files=[p.relative_to(ROOT).as_posix() for p in (run.target,run.target.with_suffix(".csv"))]
    link=f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    when=datetime.now(timezone.utc).date().isoformat()
    summary="、".join(f"{k} {n}/297" for k,n in result["groups"]["all"]["correct"].items())
    notes=[f"- {when} UTC · {run.name} · 核验 {result['status']} · {summary} · {link}",
           f"| {run.name} | 复用 024 输入，70 段视频、389 次原始提问。{link} |"]
    git("diff","--cached","--quiet")
    edits={}
    for doc,line in zip(docs,notes):
        path=ROOT/doc
        old=git("show","HEAD:"+doc)
        text=old
        if files[0] not in text:
            if doc==docs[0]:
                text=text.replace("| 待运行 | [诊断协议](../exp/025-epm-audit/README.md) | 等待 EPM 复核 |",
                                  "| 已回传 | [诊断协议](../exp/025-epm-audit/README.md) | 见 025 核验状态 |")
                end=text.find("\n## ",text.index("## 025 "))
                if end<0:
                    end=len(text)
                text=text[:end].rstrip()+"\n"+line+"\n"+text[end:]
            else:
                text=text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (old,text),f"Unrelated edit in {doc}")
        edits[path]=text
    for path,text in edits.items():
        path.write_text(text,encoding="utf8")
    git("add","--",*docs,*files)
    if git("diff","--cached","--name-only","--",*files,*docs):
        git("commit","-m","登记 025 EPM 移植核查 "+run.name,"--",*docs,*files)
    git("push","origin","HEAD:main")
    require(git("ls-remote","origin","refs/heads/main").split()[0]==git("rev-parse","HEAD").strip(),
            "Remote commit not confirmed")
    print("025 submitted",git("rev-parse","HEAD").strip(),"audit",result["status"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["worker","status","report","submit","run","run-submit"])
    parser.add_argument("revision")
    args=parser.parse_args()
    run=Audit(args.revision)
    if args.action=="status":
        print(run.root)
        print(f"025 saved {len(run.indices)-len(run.missing(METHOD))}/70, "
              f"errors {len(list((run.root/METHOD).glob('*.error')))}")
        return
    if args.action=="worker":
        return worker(run)
    import fcntl
    run.root.mkdir(exist_ok=True,parents=True)
    with (run.root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=args.action in ("run","run-submit")
        run.initialize(create=active)
        if active:
            dispatch(run)
        result=summarize(run)
        if args.action in ("run-submit","submit"):
            submit(run,result)


if __name__=="__main__":
    main()
