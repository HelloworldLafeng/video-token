"""GPU execution. One atomic checkpoint per source video, with all three treatments."""
import json
import os
from pathlib import Path
import traceback

from design import BASE_METHOD, ovo, require, save
from dispatch import recheck
from schedule import inventory
from worker import Monitor, YieldGPU, GIB
from stream import decode, replay, sample


class StampedFrame:
    """007 calls to_image only after answering questions earlier than this frame."""
    def __init__(self, backend, stamp, frame):
        self.backend, self.stamp, self.frame = backend, stamp, frame

    def to_image(self):
        self.backend.pts.append(self.stamp)
        return self.frame.to_image()


def arrived(backend, frames):
    for stamp, frame in frames:
        yield stamp, StampedFrame(backend, stamp, frame)


def load_backend(run, job, slot_lock, info):
    import fcntl
    import torch
    from PIL import Image
    from cue_model import ThreeCues

    with (run.root / ".load.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        peer = False
        other = run.root / f".gpu-{job['index']}-{3-job['slot']}.lock"
        with other.open("a") as other_lock:
            try:
                fcntl.flock(other_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                peer = True
        current = inventory().get(job["index"])
        info["admission"] = current
        recheck(job, current, peer)
        fcntl.flock(slot_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if Path("/proc/meminfo").exists():
            memory = Path("/proc/meminfo").read_text().splitlines()
            available = next((int(s.split()[1]) for s in memory if s.startswith("MemAvailable:")), None)
            if available is not None and available < 19*1024**2:
                raise YieldGPU("Low available host RAM")
        torch.manual_seed(ovo.SEED)
        free, total = torch.cuda.mem_get_info()
        if free < 19*GIB:
            raise YieldGPU(f"Only {free/GIB:.2f} GiB free after CUDA initialization")
        cap = min(free-2*GIB, (22 if job["tier"] == "idle" else 19)*GIB)
        torch.cuda.set_per_process_memory_fraction(cap/total, 0)
        print(f"Loading slot {job}; {free/GIB:.2f} GiB free, cap {cap/GIB:.2f} GiB", flush=True)
        monitor = Monitor(torch.cuda, job["tier"])
        monitor.begin()
        backend = ThreeCues(monitor)
    backend.reset("warmup")
    backend.pts.extend(float(i)*2 for i in range(ovo.CHUNK))
    backend.write([Image.new("RGB", (384, 384), (i*11, 64, 128)) for i in range(ovo.CHUNK)])
    backend.answer(dict(id="warmup", text="Is it red?", options=["Yes", "No"]))
    torch.cuda.synchronize()
    return backend, monitor


def measure(run, i, backend, monitor, tag):
    import torch
    from adapters import now

    video = run.videos[i]
    qs = run.items[video]
    backend.release()
    torch.cuda.reset_peak_memory_stats()
    monitor.begin()
    backend.slot = i
    frames = sample(decode(ovo.DATA/"videos"/video, qs[-1]["time"]), run.fps)
    row = replay(backend, arrived(backend, frames), qs, now, video)
    monitor.check()
    require(not backend.pts and backend.state.seen == backend.gradient.seen == row["frames"],
            "Frame timestamp mismatch")
    row.update(method=BASE_METHOD, run=run.identity, video=video, worker=tag,
               peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(), min_free_mib=monitor.min_free,
               torch=str(torch.__version__), forwards=backend.forward_count, pixel_s=backend.pixel_s,
               gradient_selection_s=backend.gradient_s, complete_windows=backend.state.seen//4,
               changed_extras=backend.changed)
    return run.validate(BASE_METHOD, i, row)


def work(run, info):
    import fcntl
    import torch

    job = json.loads(os.environ["GPU_JOB"])
    tag = os.environ["JOB_TAG"]
    order = sorted(run.pending(), key=lambda i: (i not in run.asi, -run.items[run.videos[i]][-1]["time"]))
    if not order:
        return
    with torch.inference_mode(), (run.root / f".{tag}.lock").open("a") as slot_lock:
        backend, monitor = load_backend(run, job, slot_lock, info)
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
                    row = measure(run, i, backend, monitor, tag)
                    save(path, row)
                    error.unlink(missing_ok=True)
                    info["completed"] += 1
                    print(f"{tag} video={i} questions={len(row['questions'])} "
                          f"frames={row['frames']} elapsed={row['wall_s']:.2f}s", flush=True)
                except Exception:
                    error.write_text(traceback.format_exc(), encoding="utf8")
                    raise


def worker(run):
    import torch
    info = dict(completed=0, reason="finished")
    try:
        work(run, info)
    except (YieldGPU, torch.cuda.OutOfMemoryError) as exc:
        info["reason"] = "CUDA OOM" if isinstance(exc, torch.cuda.OutOfMemoryError) else str(exc)
        print("Releasing GPU:", exc, flush=True)
        raise SystemExit(75)
    except Exception as exc:
        info["reason"] = type(exc).__name__
        raise
    finally:
        save(run.root / ("exit-"+os.environ["JOB_RUN"]+".json"), info)
