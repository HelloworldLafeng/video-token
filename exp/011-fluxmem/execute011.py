"""009 scheduling policy with one FluxMem instance per physical card."""
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from plan011 import HERE, METHOD, ovo, require, save
from schedule import assigned, candidates, eligible, idle, inventory
from worker import DecodeTimer, GIB, Monitor, YieldGPU


def load(run, job):
    import fcntl
    import torch
    from PIL import Image
    from backend011 import FluxBackend

    with (run.root / ".load.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = inventory().get(job["index"])
        if (not current or current["uuid"] != job["uuid"] or not eligible(current)
                or (job["tier"] == "idle" and not idle(current))):
            raise YieldGPU("GPU availability changed during admission")
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            available = next((int(s.split()[1]) for s in meminfo.read_text().splitlines()
                              if s.startswith("MemAvailable:")), None)
            if available is not None and available < 19 * 1024**2:
                raise YieldGPU("Insufficient host memory to load another instance")
        torch.manual_seed(ovo.SEED)
        free, total = torch.cuda.mem_get_info()
        if free < 19 * GIB:
            raise YieldGPU("Insufficient CUDA memory")
        # FluxMem can retain far more than 009's 4648 positions on long videos.
        cap = min(free - 2 * GIB, (60 if job["tier"] == "idle" else 26) * GIB)
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
        print(f"{current}; allocator limit {cap/GIB:.2f} GiB", flush=True)
        monitor = Monitor(torch.cuda, job["tier"])
        monitor.begin()
        backend = FluxBackend(monitor)
    backend.reset("warmup")
    images = [Image.new("RGB", (384, 384), (i*11, 64, 128)) for i in range(ovo.CHUNK)]
    for batch in (images, images[:3]):
        backend.write(batch)
        backend.answer(dict(id="warmup", text="Is it red?", options=["Yes", "No"]))
    torch.cuda.synchronize()
    return backend, monitor


def measure(run, i, job, backend, monitor):
    import torch
    from adapters import now
    from stream import decode, replay, sample

    video = run.videos[i]
    qs = run.items[video]
    backend.release()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    monitor.begin()
    timer = DecodeTimer()
    frames = sample(decode(ovo.DATA / "videos" / video, qs[-1]["time"]), run.fps)
    row = replay(backend, timer.samples(frames), qs, now, video)
    monitor.check()
    require(row["frames"] == backend.state.seen, "Incomplete memory write")
    row.update(method=METHOD, run=run.identity, video=video, decode_s=timer.seconds,
               single_readouts=backend.forwards, peak_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name(),
               gpu_index=job["index"], gpu_class=monitor.gpu_class, min_free_mib=monitor.min_free,
               max_outside_mib=monitor.max_external, torch=str(torch.__version__))
    return run.validate(METHOD, i, row)


def worker(run):
    import fcntl
    import torch
    job = dict(index=os.environ["GPU_INDEX"], uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    order = assigned(run, job, os.environ["RESERVE_PANEL"] == "1")
    try:
        with torch.inference_mode():
            backend, monitor = load(run, job)
            for i in order:
                path = run.file(i)
                if path.exists():
                    continue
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
                        row = measure(run, i, job, backend, monitor)
                        save(path, row)
                        error.unlink(missing_ok=True)
                        print(f"video={i} frames={row['frames']} questions={row['single_readouts']} "
                              f"wall={row['wall_s']:.3f}s", flush=True)
                    except Exception:
                        error.write_text(traceback.format_exc(), encoding="utf8")
                        raise
    except (YieldGPU, torch.cuda.OutOfMemoryError) as exc:
        print("Releasing GPU, pending videos can resume:", exc, flush=True)
        raise SystemExit(75)


def dispatch(run):
    import fcntl
    with (run.root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("011 is already running")
        start = time.monotonic()
        for attempt in range(2):
            pending = set(run.missing())
            if not pending:
                break
            jobs, _ = candidates()
            reserve = any(j["tier"] == "idle" for j in jobs)
            if attempt and reserve:
                jobs = [j for j in jobs if j["tier"] == "idle"]
            require(jobs, "No eligible A100, check free memory and allowed GPUs")
            children = {}
            for job in jobs[:len(pending)]:
                if not pending.intersection(assigned(run, job, reserve)):
                    continue
                i = job["index"]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                           GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
                log = run.root / f"gpu-{i}.log"
                with log.open("a") as stream:
                    children[i] = subprocess.Popen(
                        [sys.executable, "-u", str(HERE/"main.py"), "worker", run.config["code"]],
                        env=env, stdout=stream, stderr=subprocess.STDOUT)
                print(f"GPU {i}, {job['tier']}, PID {children[i].pid}, {log}", flush=True)
            codes = {i: child.wait() for i, child in children.items()}
            print("GPU exits", codes, "pending", len(run.missing()), flush=True)
            for i, code in codes.items():
                if code:
                    with (run.root / f"gpu-{i}.log").open(encoding="utf8", errors="replace") as f:
                        print("".join(f.readlines()[-15:]))
        require(not run.missing(), f"Incomplete run, see {run.root}/*.log and resume")
        print(f"This launch took {time.monotonic()-start:.2f}s including model loads.")
