"""Prepare, run and publish only the completed paired StreamingBench comparison."""
import argparse
from datetime import datetime, timezone
import os
import subprocess

from plan017 import GROUPS, METHODS, ROOT, Run, require


def status(run):
    done = [v for v in run.videos if run.done(v)]
    errors = [v for v in run.pending() if run.path(v).with_suffix(".error").exists()]
    records = [run.read(v) for v in done]
    print(f"017 {len(done)}/{len(run.videos)} videos, errors={len(errors)}, "
          f"questions={sum(len(r['questions']) for r in records)}, "
          f"answer passes={sum(r['forwards'] for r in records)}, calls={sum(r['calls'] for r in records)}")
    if errors:
        print("Failed:", errors[:10])
    print("Report:", run.result if run.result.is_file() else "pending")


def register(run, result, push):
    from analysis017 import outputs
    require(run.full and result["run_id"]==run.identity and result["videos"]==499
            and result["questions"]==2495 and result["forwards"]==2495*len(GROUPS)
            and set(result["points"])==set(METHODS), "Only complete 017 runs can be submitted")
    paths = [p.relative_to(ROOT).as_posix() for p in outputs(run)]
    docs = ["doc/experiments.md","doc/assets.md"]
    links = " · ".join(f"[{label}](../{p})" for label,p in zip(
        (run.config["code"][:10],"准确率和耗时","逐窗数据","坐标","示例帧"),paths,strict=True))
    date = datetime.now(timezone.utc).date().isoformat()
    scores = " / ".join(f"{result['points'][m]['accuracy_pct']:.2f}" for m in METHODS)
    edits = {}
    for name in docs:
        path = ROOT/name
        original = subprocess.check_output(["git","show","HEAD:"+name],cwd=ROOT,encoding="utf8")
        text = original
        if paths[0] not in text:
            if name == docs[0]:
                text = text.replace("| 017 入口已实现，服务器未运行 |","| 已评测 499 个视频、2,495 题 |")
                text = text.replace("| 待验证（017） |","| 见 017 服务器记录 |")
                times = " / ".join(f"{result['points'][m]['selection_ms']:.3f}" for m in METHODS)
                line = (f"- {date} UTC · {run.name} · KeyDiff / Temporal Difference 准确率（%）{scores} "
                        f"· 选择耗时（ms/四帧）{times} · 选择加速 {result['selection_speedup']:.2f}× "
                        f"· 锚点重合 {result['overlap']['pct']:.2f}% · {links}")
            else:
                line = f"| 017-{run.name} | 499 个视频、2,495 题，逐窗分数、选择、计时与示例在 assets/runs/017 · {links} |"
            text = text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (original,text),f"Unrelated edits in {name}")
        edits[path] = text
    if push:
        subprocess.run(["git","diff","--cached","--quiet"],cwd=ROOT,check=True)
    for path,text in edits.items():
        path.write_text(text,encoding="utf8")
    if push:
        scope = docs+paths
        subprocess.run(["git","add","--",*scope],cwd=ROOT,check=True)
        if subprocess.run(["git","diff","--cached","--quiet","--",*scope],cwd=ROOT).returncode:
            subprocess.run(["git","commit","-m",f"登记 017 KeyDiff 与时间差异评分对照与绘图数据 {run.name}",
                            "--",*scope],cwd=ROOT,check=True)
        subprocess.run(["git","push","origin","HEAD"],cwd=ROOT,check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","devices","worker","run","run-submit","status","report","register","submit"])
    p.add_argument("code")
    args = p.parse_args()
    if args.action == "devices":
        from launch017 import candidates
        candidates()
        return
    limit = os.getenv("LIMIT_VIDEOS")
    run = Run(args.code,int(limit) if limit else None)
    print(run.out,flush=True)
    if args.action in ("register","submit","run-submit"):
        require(run.full, "Smoke results must stay in assets")
    if args.action == "status":
        return status(run)
    if args.action == "worker":
        from worker017 import worker
        run.check_config()
        return worker(run)
    if args.action in ("run","run-submit","prepare"):
        run.initialize()
    else:
        run.check_config()
    if args.action == "prepare":
        return
    import fcntl
    with (run.out/".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("017 is already active")
        if args.action in ("run","run-submit"):
            from launch017 import dispatch
            dispatch(run)
        from analysis017 import summarize
        result = summarize(run)
        if args.action in ("register","submit","run-submit"):
            register(run,result,args.action!="register")


if __name__ == "__main__":
    main()
