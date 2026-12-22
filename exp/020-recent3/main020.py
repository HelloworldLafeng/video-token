"""Control 020. Only a complete paired report may update the two registries."""
import argparse
from datetime import datetime, timezone
import subprocess

from plan020 import HERE, NQUESTIONS, NVIDEOS, OURS, Study, require

ROOT = HERE.parents[1]


def status(study):
    print("019 B=16, R=3: read-only", study.config["reference_file"])
    arm = study.run
    errors = sum(arm.path(OURS, i).with_suffix(".error").is_file() for i in range(NVIDEOS))
    print(f"020 B=16 R=0: {NVIDEOS-len(arm.missing(OURS))}/{NVIDEOS}, errors={errors}")
    print("Report:", study.target if study.target.is_file() else "pending")


def register(study, result, push):
    arms = result["arms"]
    require(result["config"] == study.config and result["videos"] == NVIDEOS
            and result["questions"] == result["paired_019_predictions"] == NQUESTIONS
            and set(arms) == {0, 3}
            and all(arm["scores"]["questions"] == NQUESTIONS for arm in arms.values()),
            "Cannot submit incomplete 020")
    files = [p.relative_to(ROOT).as_posix() for p in (study.target, study.target.with_suffix(".csv"))]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{study.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    summary = " / ".join(f"{arms[n]['scores']['RT_BT']:.2f}%" for n in (0, 3))
    read_ms = " / ".join(f"{arms[n]['timing']['read_ms']['mean']:.2f}" for n in (0, 3))
    edits = {}
    for doc in docs:
        path = ROOT / doc
        original = subprocess.check_output(["git", "show", "HEAD:"+doc], cwd=ROOT, encoding="utf8")
        text = original
        if files[0] not in text:
            if doc == docs[0]:
                text = text.replace("| 020 入口已实现，服务器未运行 |", "| 已完成 R=0，复用 019 的 R=3 |")
                text = text.replace("| 待验证（020） |", "| 见 020 服务器记录 |")
                line = (f"- {date} UTC · {study.name} · 每窗 16，R=0 / R=3（019）两类均分为 "
                        f"{summary} · 补齐三帧的均分变化 {result['recent3_minus_sparse']['RT_BT_pp']:+.2f} pp · 刷新后读出（毫秒/题）{read_ms} · {link}")
                start = text.index("## 020 ")
                end = text.find("\n## ", start)
                end = len(text) if end < 0 else end
                text = text[:end].rstrip()+"\n"+line+"\n"+text[end:]
            else:
                line = f"| 020-{study.name} | 512 个视频、1,468 题，复用 019 的 16 组预测，纯稀疏组明细在 assets/runs/020 · {link} |"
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
            subprocess.run(["git", "commit", "-m", f"登记 020 每窗 16 个位置的近期三帧消融 {study.name}",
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
        from execute020 import worker
        study.initialize()
        return worker(study)
    import fcntl
    study.root.mkdir(parents=True, exist_ok=True)
    with (study.root/".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = args.action in ("run", "run-submit")
        study.initialize(create=start or args.action == "prepare")
        from report020 import reference_questions, summarize
        reference_questions(study)
        print("019 input and prediction checks passed", study.verification, flush=True)
        if args.action == "prepare":
            return
        if start:
            from execute020 import dispatch
            dispatch(study)
        result = summarize(study)
        if args.action in ("register", "submit", "run-submit"):
            register(study, result, args.action != "register")


if __name__ == "__main__":
    main()
