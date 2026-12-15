"""Dedicated 008 dispatcher. No 007 evaluation entry point or external backend is launched."""
import argparse
import os
import subprocess
import sys
import traceback

from study import BASE_METHOD, Study, ovo, require, save
from stream import decode, replay, sample


def worker(run):
    import fcntl
    import torch
    from PIL import Image
    from adapters import now
    from readout import Recent3Readout

    torch.manual_seed(ovo.SEED)
    model = None
    order = sorted(range(len(run.videos)), key=lambda i: -run.items[run.videos[i]][-1]["time"])
    with torch.inference_mode():
        for i in order:
            video = run.videos[i]
            path = run.file(i)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.is_file():
                    run.read(BASE_METHOD, i)
                    continue
                error = path.with_suffix(".error")
                try:
                    if model is None:
                        model = Recent3Readout()
                        model.reset("warmup")
                        model.write([Image.new("RGB", (384, 384), (i*11, 64, 128)) for i in range(ovo.CHUNK)])
                        model.answer(dict(id="warmup", text="Is it red?", options=["Yes", "No"]))
                        now()
                    model.release()
                    torch.cuda.reset_peak_memory_stats()
                    qs = run.items[video]
                    frames = sample(decode(ovo.DATA / "videos" / video, qs[-1]["time"]), run.fps)
                    row = replay(model, frames, qs, now, video)
                    row.update(run=run.identity, method=BASE_METHOD, video=video,
                               gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated(),
                               device=os.environ["CUDA_VISIBLE_DEVICES"], torch=str(torch.__version__))
                    save(path, run.validate(BASE_METHOD, i, row))
                    error.unlink(missing_ok=True)
                    print(f"完成 {i} {video} {len(qs)} 题，读出 B/C/D，{row['wall_s']:.1f}s", flush=True)
                except Exception:
                    error.write_text(traceback.format_exc(), encoding="utf8")
                    raise


def status(run):
    files = [run.file(i) for i in range(len(run.videos))]
    n = sum(p.is_file() for p in files)
    errors = sum(p.with_suffix(".error").is_file() for p in files)
    print(f"Recent-3 B/C/D: {n}/{len(files)}, errors={errors}", flush=True)
    return n == len(files)


def launch(run):
    if status(run):
        return
    devices = os.environ.get("GPU_IDS", "0").split(",")
    require(len(set(devices)) == len(devices) and all(g.isdecimal() for g in devices), "Invalid GPU_IDS")
    jobs = []
    for gpu in devices[:len(run.videos)]:
        log = run.root / f"gpu-{gpu}.log"
        print("log:", log, flush=True)
        with log.open("a") as f:
            jobs.append(subprocess.Popen([sys.executable, __file__, "worker", run.config["code"]],
                                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                         stdout=f, stderr=subprocess.STDOUT))
    codes = [job.wait() for job in jobs]
    require(status(run) and not any(codes), f"Worker exits {codes}; check GPU logs and resume")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "worker", "status", "report", "register", "submit"])
    parser.add_argument("revision")
    args = parser.parse_args()
    limit = os.getenv("LIMIT_VIDEOS")
    run = Study(args.revision, int(limit) if limit else None)
    print(run.root, flush=True)
    if args.action in ("register", "submit"):
        require(run.full, "Smoke results cannot be registered or submitted")
    if args.action == "status":
        status(run)
        return
    run.initialize(create=args.action in ("prepare", "run"))
    if args.action == "prepare":
        return
    if args.action == "worker":
        worker(run)
        return
    if args.action == "run":
        launch(run)
    from summary import summarize, register
    result = summarize(run)
    if args.action in ("register", "submit"):
        register(run, result, args.action == "submit")


if __name__ == "__main__":
    main()
