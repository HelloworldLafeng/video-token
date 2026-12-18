"""Once per video, share the visual and Qwen prefill across the four policies."""
from dataclasses import dataclass
import os
import time
import traceback

from plan016 import (BLOCK, CELLS, DATASET, FPS, GROUPS, MAX_WINDOWS, WINDOW,
                     previous, require, save)
from selection016 import Trace, keydiff, validate_trace, write_trace


@dataclass
class Window:
    index: int
    end: int
    embeddings: object
    positions: dict


def encode(reader, frames, trace):
    import torch
    index = trace.history.frame // WINDOW
    raw = reader.vision_grid(frames)
    grid = reader.model.apply_pooling(reader.model.multi_modal_projector(raw))
    require(grid.shape[:2] == (len(frames), CELLS), "Unexpected OneVision grid")
    tokens = grid.flatten(0, 1).unsqueeze(0)
    inputs = torch.cat((reader.prefix_embed, tokens), dim=1)
    output = reader.lm.model(inputs_embeds=inputs, use_cache=True, return_dict=True)
    # Cache layout: [batch, KV heads, prefix + visual positions, head dimension].
    # No question or previous LM state has been supplied to this prefill.
    keys = output.past_key_values[-1][0]
    require(keys.ndim == 4 and keys.shape[0] == 1 and keys.size(2) == inputs.size(1),
            "Unexpected last-layer key layout")
    scores = keydiff(keys[0, :, -tokens.size(1):, :]).cpu().numpy()
    selected = trace.select(scores)
    union = sorted(set().union(*selected.values()))
    lookup = {p:i for i,p in enumerate(union)}
    positions = {g:[lookup[p] for p in selected[g]] for g in GROUPS}
    return Window(index, trace.ends[-1], tokens[0, union].cpu(), positions)


def evaluate(reader, video, questions, samples, memory):
    trace = Trace(video)
    pts, frames, rows = [], [], []
    partial = None
    forwards = 0

    def answer_before(stamp):
        nonlocal partial, forwards
        while len(rows) < len(questions) and questions[len(rows)]["time"] < stamp:
            q = questions[len(rows)]
            if frames and partial is None:
                partial = encode(reader, frames, trace)
            windows = memory.read(partial)
            require(pts and pts[-1] <= q["time"], "Invalid question time")
            predictions = {group:reader.answer(q, windows, group) for group in GROUPS}
            forwards += len(predictions)
            row = {k:q[k] for k in ("id","task","time","frames","answer")}
            rows.append(dict(row, seen=len(pts), last_pts=pts[-1], window_ends=[w.end for w in windows],
                             predictions=predictions))

    for stamp, frame in samples:
        answer_before(stamp)
        if len(rows) == len(questions):
            break
        frames.append(frame.to_image().convert("RGB"))
        pts.append(stamp)
        partial = None
        if len(frames) == WINDOW:
            memory.append(encode(reader, frames, trace))
            frames.clear()
    answer_before(float("inf"))
    record = dict(video=video, frames=len(pts), blocks=len(pts)//BLOCK, questions=rows, forwards=forwards)
    return record, trace.arrays(pts)


def worker(run):
    import fcntl
    import torch
    import engine
    from launch016 import check_device

    require((engine.FPS,engine.WINDOW,engine.MAX_WINDOWS) == (FPS,WINDOW,MAX_WINDOWS), "001 settings changed")
    gpu = os.environ["GPU_INDEX"]
    torch.manual_seed(42)
    reader = None
    with torch.inference_mode():
        for video in sorted(run.pending(), key=lambda v:-run.items[v][-1]["time"]):
            path = run.path(video)
            if run.done(video):
                continue
            if reader is None:
                with (run.out/".load.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX)
                    check_device(gpu)
                    free, total = torch.cuda.mem_get_info()
                    require(free >= 19*1024**3, "Not enough memory after CUDA initialization")
                    torch.cuda.set_per_process_memory_fraction(min(free-2*1024**3,26*1024**3)/total,0)
                    reader = engine.Reader()
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if run.done(video):
                    continue
                error = path.with_suffix(".error")
                try:
                    start = time.perf_counter()
                    samples = engine.sampled_frames(previous.dataset_dir(DATASET)/"videos"/video)
                    record, arrays = evaluate(reader, video, run.items[video], samples, engine.Memory(video))
                    validate_trace(record,arrays)
                    trace = run.trace_path(video)
                    record.update(run=run.identity, seconds=time.perf_counter()-start, gpu_index=gpu,
                                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                                  trace=trace.name,sha256=write_trace(trace,arrays))
                    save(path,run.validate(video,record))
                    error.unlink(missing_ok=True)
                    print(f"{video} frames={record['frames']} blocks={record['blocks']} "
                          f"answers={record['forwards']} elapsed={record['seconds']:.1f}s",flush=True)
                except Exception:
                    error.write_text(traceback.format_exc(),encoding="utf8")
                    raise
