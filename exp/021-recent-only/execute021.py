"""Single causal replay, one frozen TimedE answer per recent-frame count."""
import os
import subprocess
import sys
import traceback

from plan021 import CELLS, HERE, OURS, RECENT, order_at, require, save
from execute014 import MIN_FREE, YieldGPU, assigned, candidates, load_model, measure


class EmptyHistory:
    """012 frame_ids() asks for sparse windows. There are none in any 021 arm."""
    @staticmethod
    def read(partial):
        return ()


class RecentState:
    memory = EmptyHistory()
    partial = None

    def __init__(self):
        self.seen = 0
        self.keep = max(RECENT)
        self.tail = None

    def write(self, unit, projected):
        # 007 passes both grids. Store only the projected grids, never score positions.
        require(len(projected) > 0 and projected.shape[1] == CELLS, "Bad projected grid")
        capacity = max(RECENT)
        fresh = projected[-capacity:].cpu()
        if self.tail is not None and len(fresh) < capacity:
            import torch
            fresh = torch.cat((self.tail[-(capacity - len(fresh)):], fresh))
        self.tail = fresh
        self.seen += len(projected)

    def read(self):
        n = min(self.keep, self.seen)
        require(self.keep in RECENT and n > 0 and len(self.tail) == min(self.seen, max(RECENT)),
                "Empty or invalid recent buffer")
        visual = self.tail[-n:].flatten(0, 1)
        return visual, dict(recent_frames=self.keep, start_frame=self.seen-n, end_frame=self.seen,
                            base_tokens=0, extra_tokens=len(visual), visual_tokens=len(visual))


class RecentBackend:
    def __init__(self, backend, clock):
        self.backend, self.clock = backend, clock
        self.video_index = 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def reset(self, video):
        self.backend.reset(video)
        self.backend.state = RecentState()
        self.question = 0
        self.stats = None

    def answer(self, q):
        reads = {}
        order = order_at(self.video_index, self.question)
        self.question += 1
        for n in order:
            self.backend.state.keep = n
            start = self.clock()
            prediction = self.backend.answer(q)
            elapsed = self.clock() - start
            reads[str(n)] = dict(self.backend.read_stats(), prediction=prediction, read_s=elapsed)
        self.stats = dict(readouts=reads, order=list(order))
        # replay() requires one scalar answer. All three are stored in readouts.
        return reads["3"]["prediction"]

    def read_stats(self):
        return self.stats


def worker(study):
    import fcntl
    import torch
    run = study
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
                    model, monitor = load_model(run, OURS, job)
                    from adapters import now
                    backend = RecentBackend(model, now)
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
                        backend.video_index = i
                        row = measure(run, OURS, i, job, backend, monitor)
                        save(path, row)
                        error.unlink(missing_ok=True)
                        print(f"021 recent-only 3/2/1 video={i} frames={row['frames']} wall={row['wall_s']:.3f}s")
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
    run = study
    for attempt in range(2):
        pending = set(run.missing(OURS))
        if not pending:
            break
        jobs, snapshots = candidates()
        jobs = [j for j in jobs if all(s[j["index"]]["free"] >= MIN_FREE for s in snapshots)]
        if attempt and any(j["tier"] == "idle" for j in jobs):
            jobs = [j for j in jobs if j["tier"] == "idle"]
        require(jobs, "No eligible A100 with 29 GiB free. Resume when available.")
        reserve = any(j["tier"] == "idle" for j in jobs)
        print(f"021 recent-only 3/2/1, pass {attempt+1}, {len(pending)} pending", flush=True)
        children = {}
        for job in jobs[:min(cap, len(pending))]:
            if not pending.intersection(assigned(run, job, reserve)):
                continue
            i = job["index"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                       GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
            log = run.root / f"gpu-{i}.log"
            cmd = [sys.executable, "-u", str(HERE/"main021.py"), "worker", study.config["code"]]
            with log.open("a") as stream:
                children[i] = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print(f"GPU {i} {job['tier']} PID {children[i].pid} -> {log}", flush=True)
        codes = {i: child.wait() for i, child in children.items()}
        save(run.root/f"launch-{os.getpid()}-{attempt}.json", dict(jobs=jobs, snapshots=snapshots, exits=codes))
        print("GPU exits", codes, "remaining", len(run.missing(OURS)), flush=True)
        for i, code in codes.items():
            if code:
                with (run.root/f"gpu-{i}.log").open(encoding="utf8", errors="replace") as f:
                    print("".join(f.readlines()[-12:]))
    require(not run.missing(OURS), f"Incomplete 021, see {run.root}")
