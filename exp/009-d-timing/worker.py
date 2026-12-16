"""D-only, synchronized server measurements. No instrumentation inside the LM."""
import os
from pathlib import Path
import time
import traceback

from timing_run import BASE_METHOD, FLOOR_MIB, GIB, ovo, require, save, study
from schedule import assigned, eligible, idle, inventory


class YieldGPU(Exception):
    pass


class DecodeTimer:
    """Measure sampling and advancing the PyAV iterator, excluding downstream work."""
    def __init__(self):
        self.seconds = 0.

    def samples(self, frames):
        iterator = iter(frames)
        while True:
            start = time.perf_counter()
            item = next(iterator, None)
            self.seconds += time.perf_counter() - start
            if item is None:
                break
            yield item


class Monitor:
    def __init__(self, cuda, tier):
        self.cuda = cuda
        self.tier = tier

    def begin(self):
        self.min_free = float("inf")
        self.max_external = 0
        self.calls = 0
        self.check()

    def check(self):
        free, total = self.cuda.mem_get_info()
        self.min_free = min(self.min_free, free // 2**20)
        # Includes CUDA context and non-PyTorch buffers. This is a conservative
        # indicator of sharing, not another process's exact allocation.
        outside = total - free - self.cuda.memory_reserved()
        self.max_external = max(self.max_external, outside // 2**20)
        if self.min_free < FLOOR_MIB:
            raise YieldGPU(f"Only {self.min_free} MiB free; yielding this GPU")

    def tick(self):
        self.calls += 1
        if self.calls % 8 == 0:
            self.check()

    @property
    def gpu_class(self):
        return "idle" if self.tier == "idle" and self.max_external <= 2048 else "shared"


def d_backend(monitor):
    import torch
    from readout import Recent3Readout, assemble

    class TimedD(Recent3Readout):
        def reset(self, video):
            super().reset(video)
            self.forwards = 0

        def write(self, frames):
            monitor.tick()
            super().write(frames)

        def answer(self, q):
            # Same token order, output head, option restriction and tie rule as 008.
            model = self.model
            cfg = study.VARIANTS["D"]
            labels = ovo.letters(q)
            require(2 <= len(labels) <= len(self.labels), "Unexpected option count")
            text = ovo.prompt(q)
            hidden, self.stats = self.state.read()
            visual = hidden[None].to(model.device)
            before, after = study.split_prompt(self.tokenizer, self.template, model.config.video_token_index,
                                               text, cfg["system"])
            ids = torch.tensor([before + after], device=model.device)
            embeddings = model.get_input_embeddings()(ids)
            inputs = assemble(embeddings, len(before), visual, model, cfg["image_newline"])
            lm = model.language_model
            last = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
            self.forwards += 1
            logits = lm.lm_head(last)[0, self.labels[:len(labels)]].float().tolist()
            self.stats["logits"] = logits
            return study.choice(labels, logits)

    return TimedD()


def load(run, job):
    import fcntl
    import torch
    from PIL import Image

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
        backend = d_backend(monitor)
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
    row.update(method=BASE_METHOD, arm="D", run=run.identity, video=video, decode_s=timer.seconds,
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
