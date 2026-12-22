"""Replay the original 014 timeline, replacing QA with prefix checks only."""
import os
import subprocess
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np

from plan022 import CELLS, HERE, METHOD, OURS, PREFIX, WINDOW, ovo, require, save
from profile022 import Profile, TorchOps
from execute014 import (MIN_FREE, YieldGPU, assigned, auto_frames, candidates, file_info,
                        load_model, replay)


class ModuleReplay:
    def __init__(self, backend, monitor):
        from adapters import pixels
        from engine import Memory
        self.model, self.monitor = backend.model, monitor
        self.pixels, self.memory_type = pixels, Memory
        self.ops = TorchOps(backend)
        self.dim = self.model.config.vision_config.hidden_size
        self.index = 0
        backend.release()

    def reset(self, video):
        self.profile = Profile(self.ops, video, self.index, self.dim)
        self.memory = self.memory_type(video)
        self.pending = self.partial = None
        self.seen = 0
        self.hashes = []
        # Only required by 007's replay API, not exported as measurements.
        self.kv_s = self.compression_s = None

    def warmup(self):
        from PIL import Image
        self.reset("warmup")
        self.write([Image.new("RGB", (384, 384), (i*11, 64, 128)) for i in range(ovo.CHUNK)])
        self.ops.torch.cuda.synchronize()

    def write(self, frames):
        self.monitor.tick()
        m = self.model
        x = self.pixels(m, frames).flatten(0, 1)
        raw = m.vision_tower(x, output_hidden_states=True).hidden_states[m.config.vision_feature_layer]
        projected = m.apply_pooling(m.multi_modal_projector(raw))
        require(raw.shape[-1] == self.dim and projected.shape[:2] == (len(frames), CELLS),
                "Unexpected OneVision grid")
        self.ingest(raw, projected)

    def ingest(self, raw, projected):
        self.seen += len(raw)
        if self.pending is not None:
            p, q = self.pending
            raw = self.ops.torch.cat((p, raw))
            projected = self.ops.torch.cat((q, projected))
        self.pending = self.partial = None
        for f in range(0, len(raw), WINDOW):
            x, y = raw[f:f+WINDOW], projected[f:f+WINDOW]
            start = self.profile.start
            if len(x) == WINDOW:
                ids = self.profile.complete(x, y)
                self.memory.append(self.window(start, ids))
            else:
                self.pending = x.clone(), y.clone()
                self.partial = self.window(start, self.profile.preview(x))
        require(self.profile.start + (len(self.pending[0]) if self.pending else 0) == self.seen,
                "Lost or duplicated incoming frames")

    @staticmethod
    def window(start, ids):
        return SimpleNamespace(index=start//WINDOW, positions=[start*CELLS+i for i in ids])

    def answer(self, _question):
        # Preserve the original flush boundary. No answer, options or labels enter selection.
        base = [p for w in self.memory.read(self.partial) for p in w.positions]
        self.hashes.append(ovo.digest(np.asarray(base, dtype="<i8").tobytes()))
        return None

    def read_stats(self):
        return {}


def measure(run, i, job, backend):
    video = run.videos[i]
    qs, path, ref = run.items[video], run.source(i), run.verified[i]
    require(file_info(path) == ref["source"], "Source changed after AUTO-8 validation")
    backend.index = i
    backend.monitor.begin()
    info = {}
    frames = auto_frames(path, qs[-1]["time"], info)
    log = replay(backend, frames, qs, perf_counter, video)
    backend.monitor.check()
    require(info == ref["info"] and file_info(path) == ref["source"], "Decoder or video changed")
    row = dict(run=run.identity, video=video, frames=log["frames"], input_digest=ref["digest"],
               prefixes=[{k:q[k] for k in PREFIX} for q in log["questions"]],
               position_hashes=backend.hashes, profile=backend.profile.summary(),
               gpu=backend.ops.torch.cuda.get_device_name(), gpu_index=job["index"],
               gpu_class=backend.monitor.gpu_class, torch=str(backend.ops.torch.__version__))
    return run.validate(METHOD, i, row)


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
                path = run.path(METHOD, i)
                if path.exists():
                    continue
                if backend is None:
                    model, monitor = load_model(run, OURS, job)
                    backend = ModuleReplay(model, monitor)
                    backend.warmup()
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
                        row = measure(run, i, job, backend)
                        save(path, row)
                        error.unlink(missing_ok=True)
                        print(f"022 module profile video={i} frames={row['frames']} windows={row['profile']['windows']}")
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
        pending = set(run.missing(METHOD))
        if not pending:
            break
        jobs, snapshots = candidates()
        jobs = [j for j in jobs if all(s[j["index"]]["free"] >= MIN_FREE for s in snapshots)]
        if attempt and any(j["tier"] == "idle" for j in jobs):
            jobs = [j for j in jobs if j["tier"] == "idle"]
        require(jobs, "No eligible A100 with 29 GiB free. Resume when available.")
        reserve = any(j["tier"] == "idle" for j in jobs)
        print(f"022 module profile, pass {attempt+1}, {len(pending)} pending", flush=True)
        children = {}
        for job in jobs[:min(cap, len(pending))]:
            if not pending.intersection(assigned(run, job, reserve)):
                continue
            i = job["index"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                       GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
            log = run.root / f"gpu-{i}.log"
            cmd = [sys.executable, "-u", str(HERE/"main022.py"), "worker", study.config["code"]]
            with log.open("a") as stream:
                children[i] = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print(f"GPU {i} {job['tier']} PID {children[i].pid} -> {log}", flush=True)
        codes = {i: child.wait() for i, child in children.items()}
        save(run.root/f"launch-{os.getpid()}-{attempt}.json", dict(jobs=jobs, snapshots=snapshots, exits=codes))
        print("GPU exits", codes, "remaining", len(run.missing(METHOD)), flush=True)
        for i, code in codes.items():
            if code:
                with (run.root/f"gpu-{i}.log").open(encoding="utf8", errors="replace") as f:
                    print("".join(f.readlines()[-12:]))
    require(not run.missing(METHOD), f"Incomplete 022, see {run.root}")
