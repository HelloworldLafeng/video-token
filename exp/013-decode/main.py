"""Standalone decode benchmark. No model is instantiated in the parent or any worker."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import subprocess

from plan013 import CPU, CPU_AV, FPS, GPU_AV, HERE, METHODS, RESULT, ROUNDS, RUNS, order, ovo, panel, require, save
from bench013 import checkpoint, environment, launch
from decode013 import difference, prefixes


class Run:
    def __init__(self, revision, entries, tag, full):
        require(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", tag), "Invalid RUN_TAG")
        self.entries, self.full = entries, full
        scope = "panel" if full else f"limited-{len(entries)}"
        self.name = f"ovo-{scope}-fps{FPS:g}-{tag}-{revision[:10]}"
        self.root = RUNS/self.name
        self.target = HERE/"results"/(self.name+".json") if full else self.root/"smoke.json"
        self.config = dict(experiment="013", code=revision, name=self.name, panel=entries, fps=FPS,
                           dataset_revision=ovo.OVO_REV, annotation_sha256=ovo.ANNOTATION, reference=RESULT.name,
                           cpu=CPU, cpu_av=CPU_AV, gpu_av=GPU_AV, rounds=ROUNDS, bootstrap=2000, seed=42,
                           timing="007 next(sample) + selected frame to_image RGB, exclude SHA and subprocess startup")
        self.identity = ovo.digest(json.dumps(self.config, sort_keys=True).encode())

    def runtime(self):
        saved = json.loads((self.root/"environment.json").read_text(encoding="utf8"))
        require(saved["identity"] == self.identity, "Different run configuration, choose a new RUN_TAG")
        return saved["runtime"]

    def read(self, entry):
        rec = json.loads(checkpoint(self, entry).read_text(encoding="utf8"))
        require(rec["identity"] == self.identity and rec["entry"] == entry, "Wrong checkpoint")
        ref = rec["reference"]
        require(ref["method"] == "default" and len(ref["samples"]) == entry["frames"]
                and prefixes(ref["samples"], entry["questions"]) == ref["questions"],
                "Corrupt reference")
        ordinal = self.entries.index(entry)
        active = METHODS if self.runtime()["gpu"] else tuple(CPU)
        expected = [(r, m) for r in range(ROUNDS) for m in order(ordinal, r, active)]
        require([(x["repeat"], x["method"]) for x in rec["trials"]] == expected, "Wrong trial order")
        for trial in rec["trials"]:
            if "error" in trial:
                require(trial["method"] != "default", "Reference failed")
                continue
            reason = difference(ref, trial)
            require(trial.get("mismatch") == reason, "Incorrect sample verification flag")
            require(trial["method"] != "default" or not reason, "Unstable reference")
            hw = trial["method"] == "nvdec"
            require(trial["info"]["hardware"] == hw and trial["info"]["av"] == (GPU_AV if hw else CPU_AV)
                    and trial["n"] == len(trial["samples"])
                    and all(0 < trial[k] < math.inf for k in ("decode_s", "rgb_s")), "Invalid trial")
        return rec


def status(run):
    done = [run.read(e) for e in run.entries if checkpoint(run, e).is_file()]
    trials = [t for rec in done for t in rec["trials"]]
    print(f"013 {len(done)}/{len(run.entries)} videos, {len(trials)} trials, "
          f"errors={sum('error' in t for t in trials)}, mismatch={sum('mismatch' in t for t in trials)}")
    if (run.root/"environment.json").is_file():
        state = run.runtime()
        print("NVDEC", state["gpu"]["index"] if state["gpu"] else state["skip"])
    print("Report:", run.target if run.target.is_file() else "pending")


def register(run, result, push):
    require(run.full and result["videos"] == 16 and result["frames"] == 2550 and result["questions"] == 48,
            "Only the full 013 panel can be registered")
    root = HERE.parents[1]
    files = [p.relative_to(root).as_posix() for p in (run.target, run.target.with_suffix(".csv"))]
    docs = ["doc/experiments.md", "doc/assets.md"]
    date = datetime.now(timezone.utc).date().isoformat()
    link = f"[{run.config['code'][:10]}](../{files[0]}) · [CSV](../{files[1]})"
    best = result["fastest_exact"]
    gain = result["methods"][best]["speedups"]["decode_to_rgb"]
    hw = result["methods"]["nvdec"]["coverage"]
    edits = {}
    for doc in docs:
        path = root/doc
        original = subprocess.check_output(["git", "show", "HEAD:"+doc], cwd=root, encoding="utf8")
        text = original
        if files[0] not in text:
            if doc == docs[0]:
                text = text.replace("| 013 入口已实现，服务器未运行 |", "| 已测 16 个视频，2,550 个采样帧 |")
                text = text.replace("| 待验证（013） |", "| 见 013 服务器记录 |")
                line = (f"- {date} UTC · {run.name} · 完全一致的最快输入路径 {best} {gain:.3f}× · "
                        f"NVDEC 通过 {hw['exact']}/16，差异 {hw['mismatch']}，异常 {hw['error']}，"
                        f"跳过 {hw['skipped']} · {link}")
            else:
                line = f"| 013-{run.name} | 仅复用 OVO 标注与 16 个原视频，NVDEC 通过 {hw['exact']}/16 · {link} |"
            text = text.rstrip()+"\n"+line+"\n"
        require(path.read_text(encoding="utf8") in (original, text), f"Unrelated edits in {doc}")
        edits[path] = text
    if push:
        subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root, check=True)
    for path, text in edits.items():
        path.write_text(text, encoding="utf8")
    if push:
        scope = docs+files
        subprocess.run(["git", "add", "--", *scope], cwd=root, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *scope], cwd=root).returncode:
            subprocess.run(["git", "commit", "-m", f"登记 013 视频解码与采样一致性 {run.name}",
                            "--", *scope], cwd=root, check=True)
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "run-submit", "status", "report", "register", "submit"])
    parser.add_argument("revision")
    args = parser.parse_args()
    limit = os.getenv("LIMIT_VIDEOS")
    action = args.action
    if action in ("submit", "run-submit", "register"):
        require(not limit, "Cannot submit a limited run")
    start = action in ("run", "run-submit")
    entries = panel(int(limit) if limit else None, start or action == "prepare")
    run = Run(args.revision, entries, os.getenv("RUN_TAG", "main"), not limit)
    print(run.root, flush=True)
    if action == "status":
        return status(run)
    if action == "prepare":
        state = environment()
        print("Selected", len(entries), "videos. NVDEC:", state["gpu"]["index"] if state["gpu"] else state["skip"])
        return
    if start:
        launch(run)
    from report013 import summarize
    result = summarize(run)
    if action in ("submit", "run-submit", "register"):
        register(run, result, action != "register")


if __name__ == "__main__":
    main()
