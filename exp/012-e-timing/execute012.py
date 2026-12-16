"""009 GPU admission, warmup, replay and locking, scoped to 012's worker and output."""
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from plan012 import BASE_METHOD, HERE, ovo, require, save
from schedule import assigned, candidates, eligible, idle, inventory
from worker import DecodeTimer, GIB, Monitor, YieldGPU


def load(run, job):
    import fcntl
    import torch
    from PIL import Image
    from backend012 import TimedE

    # Avoid eight simultaneous host-side model loads. Check again after waiting.
    with (run.root / ".load.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = inventory().get(job["index"])
        if (not current or current["uuid"] != job["uuid"] or not eligible(current)
                or (job["tier"] == "idle" and not idle(current))):
            raise YieldGPU("GPU availability changed while waiting for model load")
        if Path("/proc/meminfo").exists():
            available = next((int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                              if line.startswith("MemAvailable:")), None)
            if available is not None and available < 19 * 1024**2:
                raise YieldGPU("Low available host RAM")
        torch.manual_seed(ovo.SEED)
        free, total = torch.cuda.mem_get_info()
        if free < 19 * GIB:
            raise YieldGPU("Less than 19 GiB free after CUDA initialization")
        cap = min(free - 2 * GIB, (22 if job["tier"] == "idle" else 19) * GIB)
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
        print(f"{current}; CUDA free={free/GIB:.2f} GiB, allocator cap={cap/GIB:.2f} GiB", flush=True)
        monitor = Monitor(torch.cuda, job["tier"])
        monitor.begin()
        backend = TimedE(monitor)
    # Warm both steady-state writes and a query at a partial window.
    backend.reset("warmup")
    images = [Image.new("RGB", (384, 384), (i*11, 64, 128)) for i in range(ovo.CHUNK)]
    for batch in (images, images[:3]):
        backend.write(batch)
        backend.answer(dict(id="warmup", text="Is it red?", options=["Yes", "No"]))
    torch.cuda.synchronize()
    return backend, monitor, current


def measure(run, job, i, backend, monitor, admission):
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
    row.update(method=BASE_METHOD, arm="E", run=run.identity, video=video, decode_s=timer.seconds,
               single_readouts=backend.forwards, peak_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name(),
               gpu_index=job["index"], gpu_uuid=job["uuid"], gpu_class=monitor.gpu_class,
               min_free_mib=monitor.min_free, max_outside_mib=monitor.max_external,
               reserved_panel=i in run.panel, admission=admission, torch=str(torch.__version__))
    return run.validate(BASE_METHOD, i, row)


def work(run):
    import fcntl
    import torch
    job = dict(index=os.environ["GPU_INDEX"], uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    order = assigned(run, job, os.environ["RESERVE_PANEL"] == "1")
    backend = None
    with torch.inference_mode():
        for i in order:
            path = run.file(i)
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            # Acquire the model before claiming the first (often longest) video.
            if backend is None:
                backend, monitor, admission = load(run, job)
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                error = path.with_suffix(".error")
                try:
                    row = measure(run, job, i, backend, monitor, admission)
                    save(path, row)
                    error.unlink(missing_ok=True)
                    print(f"video={i} {row['gpu_class']} frames={row['frames']} "
                          f"questions={row['single_readouts']} wall={row['wall_s']:.3f}s", flush=True)
                except Exception:
                    error.write_text(traceback.format_exc(), encoding="utf8")
                    raise


def worker(run):
    import torch
    try:
        work(run)
    except (YieldGPU, torch.cuda.OutOfMemoryError) as exc:
        print("Releasing worker, incomplete videos remain eligible:", exc, flush=True)
        raise SystemExit(75)


def dispatch(run):
    import fcntl
    with (run.root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("012 is already running in this directory")
        started = time.monotonic()
        records = []
        # One fresh scheduling pass for abandoned locks or partial OOM exits.
        for attempt in range(2):
            missing = set(run.missing())
            if not missing:
                break
            jobs, snapshots = candidates()
            if attempt and any(j["tier"] == "idle" for j in jobs):
                jobs = [j for j in jobs if j["tier"] == "idle"]
            require(jobs, "No eligible A100. Check visible GPUs, free memory and load; existing records are safe.")
            reserve = any(j["tier"] == "idle" for j in jobs)
            children = []
            print(f"Pass {attempt+1}, {len(missing)} videos pending; reserve panel for idle cards: {reserve}")
            for job in jobs[:len(missing)]:
                i = job["index"]
                if not missing.intersection(assigned(run, job, reserve)):
                    continue
                log = run.root / f"gpu-{i}.log"
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                           GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
                with log.open("a") as stream:
                    proc = subprocess.Popen([sys.executable, "-u", str(HERE/"main012.py"), "worker",
                                             run.config["code"]], env=env, stdout=stream, stderr=subprocess.STDOUT)
                children.append((i, proc))
                print(f"GPU {i}, {job['tier']}, PID {proc.pid}, {log}", flush=True)
            codes = {i: proc.wait() for i, proc in children}
            records.append(dict(snapshots=snapshots, jobs=jobs, exits=codes))
            print("Worker exit codes", codes, "remaining", len(run.missing()), flush=True)
            save(run.root / f"launch-{os.getpid()}.json",
                 dict(passes=records, elapsed_s=time.monotonic()-started))
        require(not run.missing(), f"Incomplete run; check {run.root}/*.log and resume")
        if records:
            print(f"This launch: {time.monotonic()-started:.2f}s including startup and model loads.")
