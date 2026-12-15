"""One model per GPU, isolated upstream namespaces, video-level checkpoints."""
import argparse
import os
import subprocess
import sys
import traceback

from protocol import CHUNK, DATA, METHODS, REPORT_GROUPS, SEED, UPSTREAM, Run, require, save, sources
from stream import decode, replay, sample


def worker(run, method):
    import fcntl
    import torch
    from adapters import load, now

    torch.manual_seed(SEED)
    backend = None
    failures = 0
    with torch.inference_mode():
        for i in sorted(range(len(run.videos)), key=lambda i: -run.items[run.videos[i]][-1]["time"]):
            path = run.path(method, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    run.read(method, i)
                    continue
                video = run.videos[i]
                file = DATA / "videos" / video
                qs = run.items[video]
                error = path.with_suffix(".error")
                print(f"{method} {i} {video}", flush=True)
                try:
                    if backend is None:
                        backend = load(method)
                        # Exercise compression, retrieval and option readout before timing.
                        from PIL import Image
                        warm = [Image.new("RGB", (384, 384), (i * 11, 64, 128)) for i in range(CHUNK)]
                        backend.release()
                        backend.reset("warmup")
                        backend.write(warm)
                        backend.answer(dict(id="warmup", text="Is it red?", options=["Yes", "No"]))
                        now()
                    backend.release()
                    torch.cuda.reset_peak_memory_stats()
                    row = replay(backend, sample(decode(file, qs[-1]["time"]), run.fps), qs, now, video)
                    row.update(method=method, run=run.identity, video=video,
                               peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                               device=os.environ["CUDA_VISIBLE_DEVICES"], torch=str(torch.__version__))
                    save(path, run.validate(method, i, row))
                    error.unlink(missing_ok=True)
                    print(f"完成 {i} {row['frames']} 帧 {row['wall_s']:.2f}s", flush=True)
                except Exception as exc:
                    error.write_text(traceback.format_exc(), encoding="utf8")
                    traceback.print_exc()
                    failures += 1
                    if backend is None or failures >= 3 or isinstance(exc, (torch.cuda.OutOfMemoryError, RuntimeError)):
                        raise


def status(run, methods):
    ready = True
    for method in methods:
        paths = [run.path(method, i) for i in range(len(run.videos))]
        completed = sum(p.is_file() for p in paths)
        errors = sum(p.with_suffix(".error").exists() for p in paths)
        print(f"{method}: {completed}/{len(paths)}, errors={errors}", flush=True)
        ready &= completed == len(paths)
    return ready


def launch(run, methods):
    devices = os.getenv("GPU_IDS", "0").split(",")
    require(len(devices) == len(set(devices)) and all(g.isdecimal() for g in devices), "Invalid GPU_IDS")
    for method in methods:
        if status(run, (method,)):
            continue
        jobs = []
        for gpu in devices[:len(run.videos)]:
            log = run.root / f"{method}-gpu-{gpu}.log"
            print("log:", log, flush=True)
            with log.open("a") as f:
                jobs.append(subprocess.Popen([sys.executable, __file__, "worker", run.config["code"], method],
                                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                             stdout=f, stderr=subprocess.STDOUT))
        codes = [job.wait() for job in jobs]
        if any(codes):
            print(f"{method} worker exit codes: {codes}. Check logs and rerun.", flush=True)
    require(status(run, methods), "Incomplete results; no summary. Check .error files and GPU logs.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "worker", "status", "report", "register", "submit"])
    parser.add_argument("revision")
    parser.add_argument("method", nargs="?", choices=METHODS)
    args = parser.parse_args()
    selected = os.getenv("METHODS", ",".join(METHODS)).split(",")
    methods = tuple(m for m in METHODS if m in selected)
    require(len(methods) == len(selected), f"Expected comma-separated subset of {METHODS}")
    limit = os.getenv("LIMIT_VIDEOS")
    run = Run(args.revision, float(os.getenv("FPS", "0.5")), int(limit) if limit else None)
    print(run.root, flush=True)
    if args.action in ("submit", "register"):
        require(run.full and methods in REPORT_GROUPS, "Submit all five, the three baselines or the Ours pair")
    if args.action == "status":
        status(run, methods)
        return
    run.initialize(create=args.action in ("prepare", "run"))
    if args.action == "worker":
        worker(run, args.method)
        return
    if args.action in ("prepare", "run"):
        for method in methods:
            if method in UPSTREAM:
                sources(method, download=True)
        if args.action == "prepare":
            return
        launch(run, methods)
    from report import register, report
    result = report(run, methods)
    if args.action in ("register", "submit"):
        register(run, result, args.action == "submit")


if __name__ == "__main__":
    main()
