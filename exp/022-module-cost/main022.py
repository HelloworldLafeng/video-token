"""Launch, resume and publish only complete module measurements."""
import argparse
from datetime import datetime, timezone
import subprocess

from plan022 import HERE, METHOD, METHODS, NFRAMES, NQUESTIONS, NVIDEOS, Study, WINDOW, require
from report022 import outputs, summarize

ROOT = HERE.parents[1]


def status(study):
    errors = sum(study.path(METHOD, i).with_suffix(".error").is_file() for i in range(NVIDEOS))
    print(f"022 modules: {NVIDEOS-len(study.missing(METHOD))}/{NVIDEOS}, errors={errors}")
    print("Report:", study.target if study.target.is_file() else "pending")


def register(study, result, push):
    table = result["table"]
    require(result["config"] == study.config and result["videos"] == NVIDEOS
            and result["frames"] == NFRAMES and result["questions"] == NQUESTIONS
            and result["windows"] == sum(n//WINDOW for n in study.expected) > 0
            and set(table) == set(METHODS) and all(v["windows"] == result["windows"] for v in table.values()),
            "Cannot submit incomplete 022")
    files = [p.relative_to(ROOT).as_posix() for p in outputs(study)]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = (f"[{study.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]}) "
            f"· [逐窗数据](../{files[2]})")
    edits = {}
    for doc in docs:
        path = ROOT / doc
        original = subprocess.check_output(["git", "show", "HEAD:"+doc], cwd=ROOT, encoding="utf8")
        text = original
        if files[0] not in text:
            if doc == docs[0]:
                text = text.replace("| 022 入口已实现，服务器未运行 |", "| 已完成模块测量 |")
                text = text.replace("| 待验证（022） |", "| 见 022 服务器记录 |")
                line = (f"- {date} UTC · {study.name} · {result['windows']:,} 个完整窗口 · "
                        f"Anchor / Sweep 平均耗时（毫秒/四帧）{table['anchor']['total_ms']:.4f} / "
                        f"{table['sweep']['total_ms']:.4f} · 额外峰值显存与状态字节见结果表 · {link}")
                start = text.index("## 022 ")
                end = text.find("\n## ", start)
                end = len(text) if end < 0 else end
                text = text[:end].rstrip()+"\n"+line+"\n"+text[end:]
            else:
                line = f"| 022-{study.name} | 512 视频、71,688 帧、1,468 个原始问题，逐视频记录在 assets/runs/022 · {link} |"
                text = text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (original, text), f"Unrelated edits in {doc}")
        edits[path] = text
    if push:
        subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT, check=True)
    for path, text in edits.items():
        path.write_text(text, encoding="utf8")
    if push:
        paths = docs + files
        subprocess.run(["git", "add", "--", *paths], cwd=ROOT, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=ROOT).returncode:
            subprocess.run(["git", "commit", "-m", f"登记 022 Anchor 与 Sweep 分项测速和存储统计 {study.name}",
                            "--", *paths], cwd=ROOT, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "run-submit", "worker", "status",
                                           "report", "register", "submit"])
    parser.add_argument("revision")
    args = parser.parse_args()
    study = Study(args.revision)
    print(study.root, flush=True)
    if args.action == "status":
        return status(study)
    if args.action == "worker":
        from execute022 import worker
        study.initialize()
        return worker(study)
    import fcntl
    study.root.mkdir(parents=True, exist_ok=True)
    with (study.root/".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = args.action in ("run", "run-submit")
        study.initialize(create=start or args.action == "prepare")
        print("014 input checks passed", study.verification, flush=True)
        if args.action == "prepare":
            return
        if start:
            from execute022 import dispatch
            dispatch(study)
        result = summarize(study)
        if args.action in ("register", "submit", "run-submit"):
            register(study, result, args.action != "register")


if __name__ == "__main__":
    main()
