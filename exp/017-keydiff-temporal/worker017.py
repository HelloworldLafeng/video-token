"""StreamingBench paired replay. The common vision pass is outside both selection timers."""
import os
import time
import traceback

import numpy as np

from plan017 import CELLS, DATASET, FPS, GROUPS, MAX_WINDOWS, WINDOW, previous, require, save
from selector017 import Selector, synchronize
from selection016 import write_trace
from worker016 import Window
from trace017 import validate_trace


def encode(reader, frames, trace):
    index = trace.frame//WINDOW
    raw = reader.vision_grid(frames)
    grid = reader.model.apply_pooling(reader.model.multi_modal_projector(raw))
    require(grid.shape[:2] == (len(frames),CELLS), "Wrong OneVision visual grid")
    tokens = grid.flatten(0,1).unsqueeze(0)
    selected = trace.choose(reader,raw,tokens)
    union = sorted(set().union(*selected.values()))
    lookup = {pos:j for j,pos in enumerate(union)}
    positions = {g:[lookup[p] for p in selected[g]] for g in GROUPS}
    return Window(index,trace.calls[-1][0],tokens[0,union].cpu(),positions)


def warmup(reader):
    from PIL import Image
    imgs=[Image.new("RGB",(384,384),(i*11,64,128)) for i in range(WINDOW)]
    trace=Selector("warmup",0)
    for _ in range(3):
        window=encode(reader,imgs,trace)
    reader.answer(dict(text="Is it red?",options=["Yes","No"]),[window],GROUPS[0])
    synchronize()


def evaluate(reader, video, questions, samples, memory, ordinal, example_end=None, sync=synchronize):
    trace = Selector(video,ordinal,sync)
    example = np.empty(0,dtype=np.uint8)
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
            if len(pts)==example_end:
                # Keep a full, grid-aligned four-frame example before normalization.
                example = np.stack([np.asarray(im.resize(reader.size,reader.resample)) for im in frames])
            frames.clear()
    answer_before(float("inf"))
    record = dict(video=video, frames=len(pts), calls=len(trace.calls),
                  ordinal=ordinal, example_end=example_end, questions=rows, forwards=forwards)
    return record, trace.arrays(pts,example)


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
                    warmup(reader)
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
                    record, arrays = evaluate(reader, video, run.items[video], samples, engine.Memory(video),
                                              run.videos.index(video), run.examples.get(video))
                    validate_trace(record,arrays)
                    trace = run.trace_path(video)
                    record.update(run=run.identity, seconds=time.perf_counter()-start, gpu_index=gpu,
                                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                                  trace=trace.name,sha256=write_trace(trace,arrays))
                    save(path,run.validate(video,record))
                    error.unlink(missing_ok=True)
                    print(f"{video} frames={record['frames']} calls={record['calls']} "
                          f"answers={record['forwards']} elapsed={record['seconds']:.1f}s",flush=True)
                except Exception:
                    error.write_text(traceback.format_exc(),encoding="utf8")
                    raise
