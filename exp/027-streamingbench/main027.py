"""Server controller, resumable checks, aggregate publication and read-only status."""
import argparse
from datetime import datetime, timezone
import subprocess

from plan027 import DATA, HERE, QUESTIONS, ROOT, ROWS, VIDEOS, Run, name_for, require, workspace

PENDING = "| 待运行 | [协议与入口](../exp/027-streamingbench/README.md) | 等待八组结果 |"
DONE = "| 已完成 | [协议与入口](../exp/027-streamingbench/README.md) | 见 027 服务器记录 |"


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,encoding="utf8")


def edits(doc,old,note,link):
    if link in old:
        return old
    if doc=="doc/experiments.md":
        start = old.index("## 027 ")
        end = old.find("\n## ",start)
        if end<0:
            end = len(old)
        return (old[:end].rstrip()+"\n"+note+"\n"+old[end:]).replace(PENDING,DONE)
    return old.rstrip()+"\n"+note+"\n"


def submit(run,result):
    require(list(result["table"])==list(ROWS) and result["questions"]==QUESTIONS
            and result["videos"]==VIDEOS,"Refuse incomplete submission")
    files = [p.relative_to(ROOT).as_posix() for p in (run.target,run.target.with_suffix(".csv"))]
    links = f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    scores = "、".join(f"{k} {t['scores']['accuracy']:.2f}%" for k,t in result["table"].items())
    date = datetime.now(timezone.utc).date().isoformat()
    check = run.verification
    audit = check["sample_332"]
    info = (f"sample_332 记录 {len(audit['invalid_packets'])} 个解码异常包，"
            f"{audit['corrupt_frames']} 个标记损坏帧，最大相邻帧间隔 {audit['max_gap_s']:.3f} 秒。")
    notes = {"doc/experiments.md":f"- {date} UTC · {run.name} · 500 段、2,500 题。按题准确率 {scores}。{info}{links}",
             "doc/assets.md":f"| {run.name} | StreamingBench 48872fa7 全部 500 段，{check['frames']:,} 个采样帧。"
                             f"复用 OneVision 0d506805 与 Qwen2.5-VL cc594898。{info}{links} |"}
    paths = [*notes,*files]
    git("diff","--cached","--quiet")
    require(git("branch","--show-current").strip()=="main","Only submit from main")
    changes = {}
    for doc,line in notes.items():
        old = git("show","HEAD:"+doc)
        text = edits(doc,old,line,files[0])
        path = ROOT/doc
        require(path.read_text(encoding="utf8") in (old,text), f"Unrelated edit in {doc}")
        changes[path] = text
    for path,text in changes.items():
        path.write_text(text,encoding="utf8")
    git("add","--",*paths)
    if git("diff","--cached","--name-only","--",*paths):
        git("commit","-m","登记 027 StreamingBench 两骨干八方法 "+run.name,"--",*paths)
    git("push","origin","HEAD:main")
    head = git("rev-parse","HEAD").strip()
    require(git("ls-remote","origin","refs/heads/main").split()[0]==head,"Remote commit not confirmed")
    print("027 submitted",head)


def status(code):
    from assets027 import PACKS,STAGE,ready
    import shutil
    root = workspace(code)
    n = sum(ready(DATA/"videos"/f"sample_{i}/video.mp4") for i in range(1,VIDEOS+1))
    print("027",root,"free GiB",round(shutil.disk_usage(ROOT).free/2**30,1))
    print(f"Real-Time videos: {n}/{VIDEOS}")
    for first,(size,_) in PACKS.items():
        part = STAGE/f"Real-Time Visual Understanding_{first}-{first+49}.zip.part"
        if part.is_file():
            print(f"{part.name}: {part.stat().st_size/2**30:.2f}/{size/2**30:.2f} GiB")
    for key in ("verified",*ROWS):
        folder = root/key
        count = len(list(folder.glob("video-*.json")))
        errors = list(folder.glob("video-*.error"))
        print(f"{key:16} {count:3}/{VIDEOS}, errors={len(errors)}",errors[0] if errors else "")
    print("CSV:",(HERE/"results"/(name_for(code)+".csv")).is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","verify","run","run-submit","report","submit","status","worker"))
    parser.add_argument("revision")
    parser.add_argument("key",choices=tuple(ROWS),nargs="?")
    args = parser.parse_args()
    code = args.revision
    if args.action=="status":
        return status(code)
    from verify027 import initialize
    if args.action=="worker":
        from execute027 import worker
        require(args.key in ROWS,"Missing worker row")
        return worker(Run(code),args.key)
    import fcntl
    root = workspace(code)
    root.mkdir(parents=True,exist_ok=True)
    with (root/".launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print("027",code,args.action,root)
        create = args.action in ("prepare","verify","run","run-submit")
        if create:
            from assets027 import prepare
            run = prepare(code)
        else:
            run = Run(code)
        if args.action=="prepare":
            return
        initialize(run,create)
        if args.action=="verify":
            return
        if args.action in ("run","run-submit"):
            from execute027 import dispatch
            dispatch(run)
        from report027 import summarize
        result = summarize(run)
        if args.action in ("run-submit","submit"):
            submit(run,result)


if __name__=="__main__":
    main()
