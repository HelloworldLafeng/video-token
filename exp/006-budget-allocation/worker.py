"""One frozen model per GPU. Lazy KeyDiff path for independent timing."""
import argparse
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import subprocess
import time
import traceback

import torch

from policies import CELLS, WINDOW, History
from protocol import DATASET, FPS, MAX_WINDOWS, Run, save
import engine
from data import dataset_dir


@dataclass
class Window:
    index: int
    embeddings: torch.Tensor
    positions: dict


@torch.inference_mode()
def encode(reader, frames, history, index):
    # The common vision and projection steps are independent of the language model.
    raw = reader.vision_grid(frames)
    features = reader.model.apply_pooling(reader.model.multi_modal_projector(raw))
    if features.shape[1] != CELLS:
        raise ValueError("Expected the 14x14 OneVision video grid")
    tokens = features.flatten(0, 1).unsqueeze(0)
    # Start the map timers only once the shared backbone has finished.
    torch.cuda.synchronize()

    def key_scores():
        output = reader.lm.model(inputs_embeds=torch.cat((reader.prefix_embed, tokens), dim=1),
                                 use_cache=True, return_dict=True)
        keys = output.past_key_values[-1][0][0, :, -tokens.shape[1]:].float().mean(dim=0)
        keys = keys.reshape(len(frames), CELLS, -1)
        return torch.diff(keys, dim=1, prepend=keys[:, :1]).norm(dim=-1).cpu().numpy()

    def vision():
        # The temporal branch uses pooled SigLIP features before projection/RoPE.
        grid = reader.model.apply_pooling(raw)
        return torch.nn.functional.normalize(grid.float(), dim=-1)

    selected = history.choose(len(frames), key_scores, vision)
    union = sorted(set().union(*selected.values()))
    lookup = {i: j for j, i in enumerate(union)}
    positions = {g: [lookup[i] for i in ids] for g, ids in selected.items()}
    return Window(index, tokens[0, union].cpu(), positions)


GIB = 1024**3


class YieldDevice(Exception):
    """Release only our process on pressure, leaving the video uncommitted."""


def headroom():
    if os.getenv("GPU_ROLE") in ("helper", "second") and torch.cuda.mem_get_info()[0] < 2*GIB:
        raise YieldDevice("less than 2 GiB free")


def load_reader(run):
    # Serialize CPU-side weight materialization when starting several model replicas.
    with (run.out / ".load.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        role = os.getenv("GPU_ROLE", "main")
        if role == "helper":
            # Loading is serialized; the scheduler's initial snapshots may now be stale.
            from launch import inventory
            try:
                _, free_mib, load, _ = inventory()[os.environ["GPU_INDEX"]]
            except (OSError, subprocess.SubprocessError, KeyError) as exc:
                raise YieldDevice("cannot refresh GPU availability") from exc
            if free_mib < 21504 or load is None or load > 25:
                raise YieldDevice("GPU no longer idle enough for an extra worker")
        if role != "main" and Path("/proc/meminfo").is_file():
            available = next((int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                              if line.startswith("MemAvailable:")), None)
            if available is not None and available < 19*1024**2:
                raise YieldDevice("low host memory")
        free, total = torch.cuda.mem_get_info()
        if free < 20*GIB:
            raise YieldDevice("less than 20 GiB free before model load")
        cap = 18 if role == "helper" or free < 25*GIB else 22
        torch.cuda.set_per_process_memory_fraction(cap*GIB / total, 0)
        print(f"{role}: free {free/GIB:.2f} GiB, PyTorch allocator limit {cap} GiB")
        return engine.Reader()


def evaluate(reader, video, items, history=None):
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    memory = engine.Memory(video)
    history = history or History(video)
    frames, rows = [], []
    qa_seconds = 0.0
    index = 0
    partial = None

    def answer_before(stamp):
        nonlocal partial, qa_seconds
        while len(rows) < len(items) and items[len(rows)]["time"] < stamp:
            q = items[len(rows)]
            if frames and partial is None:
                partial = encode(reader, frames, history, index)
            windows = memory.read(partial)
            begin = time.perf_counter()
            predictions = {g: reader.answer(q, windows, g) for g in history.groups}
            qa_seconds += time.perf_counter() - begin
            row = {k: q[k] for k in ("id", "task", "time", "frames", "answer")}
            rows.append(dict(row, n_windows=len(windows), predictions=predictions))

    path = dataset_dir(DATASET) / "videos" / video
    for stamp, frame in engine.sampled_frames(path):
        answer_before(stamp)
        if len(rows) == len(items):
            break
        frames.append(frame.to_image().convert("RGB"))
        partial = None
        if len(frames) == WINDOW:
            if index % 16 == 0:
                headroom()
            memory.append(encode(reader, frames, history, index))
            frames.clear()
            index += 1
    answer_before(float("inf"))
    torch.cuda.synchronize()
    return dict(video=video, questions=rows, diagnostics=history.diagnostics(),
                worker=os.getenv("WORKER_TAG", "profile"),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                seconds=time.perf_counter()-start, qa_seconds=qa_seconds, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run = Run(args.revision, args.limit)
    run.check_config()
    if (engine.FPS, engine.WINDOW, engine.MAX_WINDOWS) != (FPS, WINDOW, MAX_WINDOWS):
        raise ValueError("001 sampling or memory settings changed")
    # Avoid claiming the longest remaining video while waiting for the load lock.
    reader = load_reader(run)
    # Dispatch the longest prefixes first to avoid a large single-GPU tail.
    for video in sorted(run.videos, key=lambda v: -run.items[v][-1]["time"]):
        path = run.path(video)
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            headroom()
            print(f"开始 {video}", flush=True)
            error = path.with_suffix(".error")
            try:
                record = evaluate(reader, video, run.items[video])
                record["run"] = run.identity
                save(path, run.validate(video, record))
            except (YieldDevice, torch.cuda.OutOfMemoryError):
                error.write_text(traceback.format_exc())
                raise
            except Exception:
                error.write_text(traceback.format_exc())
                print(f"失败 {video}，详见 {error}", flush=True)
                traceback.print_exc()
                continue
            error.unlink(missing_ok=True)
            print(f"完成 {video}，{record['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (YieldDevice, torch.cuda.OutOfMemoryError) as exc:
        print("Leaving GPU; unfinished work remains eligible for retry:", exc)
        raise SystemExit(75)
