"""Run and submit only the two new Ours-E allocations after 014."""
import argparse
from datetime import datetime, timezone
import subprocess

from plan015 import BUDGET, HERE, NQUESTIONS, NVIDEOS, OURS, REFERENCE, TRIALS, Study, require


def status(study):
    print("014 32+32:", "report ready" if study.base.target.is_file() else "waiting for 014")
    for n, arm in study.arms.items():
        errors = sum(arm.path(OURS,i).with_suffix(".error").is_file() for i in range(NVIDEOS))
        print(f"015 {n}+{BUDGET-n}: {NVIDEOS-len(arm.missing(OURS))}/{NVIDEOS}, errors={errors}")
    print("Report:", study.target if study.target.is_file() else "pending")


def register(study, result, push):
    arms = result["arms"]
    require(result["videos"] == NVIDEOS and set(arms) == {REFERENCE,*TRIALS}
            and all(arm["scores"]["questions"] == NQUESTIONS for arm in arms.values()), "Incomplete study")
    root = HERE.parents[1]
    files = [p.relative_to(root).as_posix() for p in (study.target,study.target.with_suffix(".csv"))]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{study.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    summary = " / ".join(f"{arms[n]['scores']['RT_BT']:.2f}%" for n in sorted(arms))
    edits = {}
    for doc in docs:
        path = root/doc
        original = subprocess.check_output(["git","show","HEAD:"+doc], cwd=root, encoding="utf8")
        text = original
        if files[0] not in text:
            if doc == docs[0]:
                text = text.replace("| 015 入口已实现，服务器未运行 |", "| 已完成两组新增比例，复用 014 对照 |")
                text = text.replace("| 待验证（015） |", "| 见 015 服务器记录 |")
                if "## 015 " not in text:
                    text = text.rstrip() + "\n\n## 015 Anchor 与 Oldest 的预算比例\n"
                line = (f"- {date} UTC · {study.name} · 16+48 / 32+32（014） / 48+16 两类均分分别为 "
                        f"{summary} · {link}")
            else:
                line = f"| 015-{study.name} | 复用 014 的 AUTO-8 校验、主模型、512 个视频与 32+32 明细 · {link} |"
            text = text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (original,text), f"Unrelated edits in {doc}")
        edits[path] = text
    if push:
        subprocess.run(["git","diff","--cached","--quiet"], cwd=root, check=True)
    for path,text in edits.items():
        path.write_text(text,encoding="utf8")
    if push:
        paths = docs+files
        subprocess.run(["git","add","--",*paths],cwd=root,check=True)
        if subprocess.run(["git","diff","--cached","--quiet","--",*paths],cwd=root).returncode:
            subprocess.run(["git","commit","-m",f"登记实验 015 预算比例独立对照 {study.name}",
                            "--",*paths],cwd=root,check=True)
        subprocess.run(["git","push","origin","HEAD"],cwd=root,check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run","run-submit","status","worker","report","register","submit"])
    p.add_argument("revision")
    p.add_argument("anchors",nargs="?",type=int,choices=TRIALS)
    args = p.parse_args()
    study = Study(args.revision)
    print(study.root, flush=True)
    if args.action == "status":
        return status(study)
    if args.action == "worker":
        from execute015 import worker
        study.initialize()
        return worker(study,args.anchors)
    import fcntl
    study.root.mkdir(parents=True,exist_ok=True)
    with (study.base.root/".launch.lock").open("a") as previous, (study.root/".launch.lock").open("a") as lock:
        fcntl.flock(previous, fcntl.LOCK_EX)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = args.action in ("run","run-submit")
        study.initialize(create=start)
        if start:
            from execute015 import dispatch
            dispatch(study)
        from report015 import summarize
        result = summarize(study)
        if args.action in ("register","submit","run-submit"):
            register(study,result,args.action != "register")


if __name__ == "__main__":
    main()
