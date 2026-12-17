"""Isolate upstream packages per process and time each method on a fresh AUTO-8 stream."""
import os
from pathlib import Path
import subprocess
import sys
import traceback

from plan014 import DECODER, HERE, LABEL, METHODS, MIN_FREE, OURS, file_info, ovo, require, save, upstream
from schedule import assigned, candidates, idle, inventory
from worker import DecodeTimer, GIB, Monitor, YieldGPU
from stream import replay
from verify014 import auto_frames, require_full


def prepare_sources():
    for method in METHODS:
        if method in ovo.UPSTREAM:
            ovo.sources(method, download=True)
    upstream.prepare()


def backend_for(method, monitor):
    if method == OURS:
        from backend012 import TimedE
        return TimedE(monitor)
    if method == "fluxmem":
        from backend011 import FluxBackend
        return FluxBackend(monitor)
    require(method in ("rekv", "hermes", "mukv"), "Unexpected method")
    from adapters import load
    backend = load(method)
    write = backend.write

    def monitored(frames):
        monitor.tick()
        write(frames)

    backend.write = monitored
    return backend


def load_model(run, method, job):
    import fcntl
    import torch
    from PIL import Image
    with (run.root / ".load.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = inventory().get(job["index"])
        if (not current or current["uuid"] != job["uuid"] or current["free"] < MIN_FREE
                or current["load"] > 25 or (job["tier"] == "idle" and not idle(current))):
            raise YieldGPU("GPU availability changed while waiting for model load")
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            available = next((int(s.split()[1]) for s in meminfo.read_text().splitlines()
                              if s.startswith("MemAvailable:")), None)
            if available is not None and available < 19*1024**2:
                raise YieldGPU("Insufficient host RAM")
        torch.manual_seed(ovo.SEED)
        free, total = torch.cuda.mem_get_info()
        if free < 27*GIB:
            raise YieldGPU("Insufficient free memory after CUDA initialization")
        torch.cuda.set_per_process_memory_fraction(min(free-2*GIB, 60*GIB)/total, 0)
        monitor = Monitor(torch.cuda, job["tier"])
        monitor.begin()
        print(f"Loading {LABEL[method]} on GPU {job['index']}, free={free/GIB:.1f} GiB")
        backend = backend_for(method, monitor)
    # All methods warm the same complete chunk and one question, outside the clocks.
    backend.release()
    backend.reset("warmup")
    backend.write([Image.new("RGB", (384, 384), (i*11, 64, 128)) for i in range(ovo.CHUNK)])
    backend.answer(dict(id="warmup", text="Is it red?", options=["Yes", "No"]))
    torch.cuda.synchronize()
    return backend, monitor


def measure(run, method, i, job, backend, monitor):
    import torch
    from adapters import now

    ref = run.verified[i]
    path = run.source(i)
    video = run.videos[i]
    qs = run.items[video]
    require(file_info(path) == ref["source"], f"Video changed after verification: {video}")
    backend.release()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    monitor.begin()
    info = {}
    timer = DecodeTimer()
    frames = auto_frames(path, qs[-1]["time"], info)
    row = replay(backend, timer.samples(frames), qs, now, video)
    monitor.check()
    require(info == ref["info"] and file_info(path) == ref["source"], "Decoder or file changed")
    row.update(method=method, run=run.identity, video=video, input_digest=ref["digest"],
               decoder=DECODER, decode_s=timer.seconds, reserved_panel=i in run.panel,
               peak_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
               gpu=torch.cuda.get_device_name(), gpu_index=job["index"], gpu_class=monitor.gpu_class,
               min_free_mib=monitor.min_free, max_outside_mib=monitor.max_external,
               torch=str(torch.__version__))
    if method in (OURS, "fluxmem"):
        row["single_readouts"] = backend.forwards
    if method == OURS:
        row["arm"] = "E"
    return run.validate(method, i, row)


def worker(run, method):
    # Even invoking the worker directly cannot bypass verification or run an ablation.
    require(method in METHODS, "Only the five main methods are allowed")
    require_full(run)
    import fcntl
    import torch
    job = dict(index=os.environ["GPU_INDEX"], uuid=os.environ["CUDA_VISIBLE_DEVICES"], tier=os.environ["GPU_TIER"])
    order = assigned(run, job, os.environ["RESERVE_PANEL"] == "1")
    backend = None
    try:
        with torch.inference_mode():
            for i in order:
                path = run.path(method, i)
                if path.is_file():
                    continue
                if backend is None:
                    backend, monitor = load_model(run, method, job)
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
                        row = measure(run, method, i, job, backend, monitor)
                        save(path, row)
                        error.unlink(missing_ok=True)
                        print(f"{LABEL[method]} video={i} frames={row['frames']} "
                              f"decode={row['decode_s']:.2f}s wall={row['wall_s']:.2f}s", flush=True)
                    except Exception:
                        error.write_text(traceback.format_exc(), encoding="utf8")
                        raise
    except (YieldGPU, torch.cuda.OutOfMemoryError) as exc:
        print("Releasing GPU, unfinished videos can resume:", exc, flush=True)
        raise SystemExit(75)


def dispatch(run):
    require_full(run)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    cap = min(int(os.getenv("MAX_GPUS", "4")), max(1, cpus//8))
    require(cap > 0, "MAX_GPUS must be positive")
    records = []
    for method in METHODS:
        for attempt in range(2):
            pending = set(run.missing(method))
            if not pending:
                break
            jobs, snapshots = candidates()
            jobs = [j for j in jobs if all(state[j["index"]]["free"] >= MIN_FREE for state in snapshots)]
            if attempt and any(j["tier"] == "idle" for j in jobs):
                jobs = [j for j in jobs if j["tier"] == "idle"]
            jobs = jobs[:min(cap, len(pending))]
            require(jobs, "No eligible A100 with 29 GiB free. Existing checkpoints are safe.")
            reserve = any(j["tier"] == "idle" for j in jobs)
            print(f"014 {LABEL[method]}: {len(pending)} pending, pass {attempt+1}", flush=True)
            children = {}
            for job in jobs:
                if not pending.intersection(assigned(run, job, reserve)):
                    continue
                gpu = job["index"]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=gpu,
                           GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
                log = run.root / f"{method}-gpu-{gpu}.log"
                with log.open("a") as stream:
                    children[gpu] = subprocess.Popen(
                        [sys.executable, "-u", str(HERE/"main014.py"), "worker", run.config["code"], method],
                        env=env, stdout=stream, stderr=subprocess.STDOUT)
                print(f"GPU {gpu} {job['tier']} PID {children[gpu].pid} -> {log}", flush=True)
            codes = {k: proc.wait() for k, proc in children.items()}
            records.append(dict(method=method, jobs=jobs, snapshots=snapshots, exits=codes))
            save(run.root/f"launch-{os.getpid()}.json", records)
            print(f"014 {method} GPU exits {codes}. Remaining: {len(run.missing(method))}", flush=True)
            for gpu, code in codes.items():
                if code:
                    with (run.root / f"{method}-gpu-{gpu}.log").open(encoding="utf8", errors="replace") as f:
                        print("".join(f.readlines()[-12:]))
        require(not run.missing(method), f"Incomplete {method}. Check {run.root} and resume.")
