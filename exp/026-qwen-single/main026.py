"""026 server entry point. Only verified complete runs can be submitted."""
import argparse
import subprocess
from datetime import datetime,timezone

from plan026 import METHOD, NFRAMES, NQUESTIONS, NVIDEOS, ROOT, SingleRun, require
from report026 import summarize


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,encoding="utf8")


def submit(run,result):
    require(result["config"]==run.config and set(result["table"])=={METHOD} and
            (result["videos"],result["questions"],result["frames"])==(NVIDEOS,NQUESTIONS,NFRAMES),
            "Refusing to submit a partial or mixed 026 run")
    docs=["doc/experiments.md","doc/assets.md"]
    files=[p.relative_to(ROOT).as_posix() for p in (run.target,run.target.with_suffix(".csv"))]
    link=f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    item=result["table"][METHOD]
    s,t=item["scores"],item["timing"]
    when=datetime.now(timezone.utc).date().isoformat()
    diffs=result["check_025"]["mismatches"]
    note=(f"- {when} UTC · {run.name} · 逐帧 VASTER · RT {s['RT']:.2f}%、BT {s['BT']:.2f}%、"
          f"均分 {s['RT_BT']:.2f}% · 端到端 {t['seconds_per_video_minute']:.3f} 秒/视频分钟，"
          f"平均响应 {t['response_ms']['mean']:.2f} ms，峰值 {t['peak_allocated_bytes']/2**30:.2f} GiB。"
          f"与 025 重叠题的位置摘要差异 {len(diffs['layout'])} 题，预测差异 {len(diffs['prediction'])} 题。{link}")
    asset=f"| {run.name} | 复用 024 Qwen 权重和 OVO-Bench，512 段视频、71,688 个单帧网格。{link} |"
    git("diff","--cached","--quiet")
    edits={}
    for doc,line in zip(docs,(note,asset)):
        path=ROOT/doc
        old=git("show","HEAD:"+doc)
        text=old
        if files[0] not in old:
            if doc==docs[0]:
                text=text.replace("| 待运行 | [协议与入口](../exp/026-qwen-single/README.md) | 等待单组结果 |",
                                  "| 已完成 | [协议与入口](../exp/026-qwen-single/README.md) | 见 026 服务器记录 |")
                end=text.find("\n## ",text.index("## 026 "))
                if end<0:
                    end=len(text)
                text=text[:end].rstrip()+"\n"+line+"\n"+text[end:]
            else:
                text=text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (old,text),f"Unrelated edits in {doc}")
        edits[path]=text
    for path,text in edits.items():
        path.write_text(text,encoding="utf8")
    git("add","--",*docs,*files)
    if git("diff","--cached","--name-only","--",*docs,*files):
        git("commit","-m","登记 026 逐帧 VASTER 实测 "+run.name,"--",*docs,*files)
    git("push","origin","HEAD:main")
    require(git("ls-remote","origin","refs/heads/main").split()[0]==git("rev-parse","HEAD").strip(),
            "Remote commit not confirmed")
    print("026 submitted",git("rev-parse","HEAD").strip())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","worker","run","report","submit","run-submit","status"])
    parser.add_argument("revision")
    args=parser.parse_args()
    run=SingleRun(args.revision)
    if args.action=="status":
        print(run.root)
        print(f"026 single VASTER: {NVIDEOS-len(run.missing(METHOD))}/{NVIDEOS} videos, "
              f"errors={len(list((run.root/METHOD).glob('*.error')))}")
        print("Report:",run.target if run.target.exists() else "pending")
        return
    if args.action=="worker":
        from execute026 import worker
        return worker(run)
    import fcntl
    run.root.mkdir(parents=True,exist_ok=True)
    with (run.root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.initialize(create=args.action in ("prepare","run","run-submit"))
        print("026 verified",run.verification)
        if args.action=="prepare":
            return
        if args.action in ("run","run-submit"):
            from execute026 import dispatch
            dispatch(run)
        result=summarize(run)
        if args.action in ("submit","run-submit"):
            submit(run,result)


if __name__=="__main__":
    main()
