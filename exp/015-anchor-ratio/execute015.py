"""Run one ratio at a time with 014's admission, timing and replay functions."""
import os
import subprocess
import sys
import traceback

from plan015 import BUDGET, HERE, OURS, TRIALS, ovo, policy_for, require, save
from execute014 import MIN_FREE, YieldGPU, assigned, candidates, load_model, measure


class SplitBackend:
    """Keep TimedE's writes and answers. Replace only the fresh per-video history."""
    def __init__(self, backend, anchors):
        self.backend = backend
        self.policy = policy_for(anchors)

    def __getattr__(self, key):
        return getattr(self.backend, key)

    def reset(self, video):
        self.backend.reset(video)
        self.backend.state.history = self.policy.History(video, ("time_time",), (ovo.SEED,))


def worker(study, n):
    require(n in TRIALS, "The 32+32 baseline is read-only")
    import fcntl
    import torch
    run = study.arms[n]
    job = dict(index=os.environ["GPU_INDEX"], uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    order = assigned(run, job, os.environ["RESERVE_PANEL"] == "1")
    backend = None
    try:
        with torch.inference_mode():
            for i in order:
                path = run.path(OURS, i)
                if path.exists():
                    continue
                if backend is None:
                    # The 014 loader warms one synthetic clip. Only the selected split sees real frames.
                    model, monitor = load_model(run, OURS, job)
                    backend = SplitBackend(model, n)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.exists():
                        continue
                    error = path.with_suffix(".error")
                    try:
                        row = measure(run, OURS, i, job, backend, monitor)
                        row.update(anchors=n, oldest=BUDGET-n,
                                   counts_by_frame=backend.state.history.by_frame["time"].tolist())
                        save(path, study.check_row(n, i, row))
                        error.unlink(missing_ok=True)
                        print(f"015 {n}+{BUDGET-n} video={i} frames={row['frames']} wall={row['wall_s']:.3f}s")
                    except Exception:
                        error.write_text(traceback.format_exc(), encoding="utf8")
                        raise
    except (YieldGPU, torch.cuda.OutOfMemoryError) as exc:
        print("GPU released, remaining videos can resume:", exc)
        raise SystemExit(75)


def dispatch(study):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    cap = min(int(os.getenv("MAX_GPUS", "4")), max(1, cpus//8))
    require(cap > 0, "MAX_GPUS must be positive")
    for n in TRIALS:
        run = study.arms[n]
        for attempt in range(2):
            pending = set(run.missing(OURS))
            if not pending:
                break
            jobs, snapshots = candidates()
            jobs = [j for j in jobs if all(s[j["index"]]["free"] >= MIN_FREE for s in snapshots)]
            if attempt and any(j["tier"] == "idle" for j in jobs):
                jobs = [j for j in jobs if j["tier"] == "idle"]
            jobs = jobs[:min(cap, len(pending))]
            require(jobs, "No eligible A100 with 29 GiB free. Existing checkpoints are safe.")
            reserve = any(j["tier"] == "idle" for j in jobs)
            print(f"015 Anchor {n} + Oldest {BUDGET-n}, pass {attempt+1}, {len(pending)} pending", flush=True)
            children = {}
            for job in jobs:
                if not pending.intersection(assigned(run, job, reserve)):
                    continue
                i = job["index"]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                           GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
                log = run.root/f"gpu-{i}.log"
                with log.open("a") as stream:
                    children[i] = subprocess.Popen(
                        [sys.executable, "-u", str(HERE/"main015.py"), "worker", study.config["code"], str(n)],
                        env=env, stdout=stream, stderr=subprocess.STDOUT)
                print(f"GPU {i} {job['tier']} PID {children[i].pid} -> {log}", flush=True)
            codes = {i: child.wait() for i, child in children.items()}
            save(run.root/f"launch-{os.getpid()}-{attempt}.json",dict(jobs=jobs, snapshots=snapshots, exits=codes))
            print("GPU exits", codes, "remaining", len(run.missing(OURS)), flush=True)
            for i,code in codes.items():
                if code:
                    with (run.root/f"gpu-{i}.log").open(encoding="utf8", errors="replace") as f:
                        print("".join(f.readlines()[-12:]))
        require(not run.missing(OURS), f"Incomplete arm {n}, see {run.root}")
