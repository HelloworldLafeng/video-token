"""One frozen model per GPU. All variants share each window's prefill."""
import argparse
from dataclasses import dataclass
import fcntl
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
    # Match 001.Reader.encode through post-RoPE KeyDiff. 001 remains immutable.
    raw = reader.vision_grid(frames)
    features = reader.model.apply_pooling(reader.model.multi_modal_projector(raw))
    if features.shape[1] != CELLS:
        raise ValueError("Expected the 14x14 OneVision video grid")
    tokens = features.flatten(0, 1).unsqueeze(0)
    output = reader.lm.model(inputs_embeds=torch.cat((reader.prefix_embed, tokens), dim=1),
                             use_cache=True, return_dict=True)
    keys = output.past_key_values[-1][0][0, :, -tokens.shape[1]:].float().mean(dim=0)
    keys = keys.reshape(len(frames), CELLS, -1)
    scores = torch.diff(keys, dim=1, prepend=keys[:, :1]).norm(dim=-1).flatten()
    scores = scores.cpu().numpy()
    vision = None
    if history.need_visual:
        start = time.perf_counter()
        grid = reader.model.apply_pooling(raw)
        vision = torch.nn.functional.normalize(grid.float(), dim=-1).cpu().numpy()
        history.prepare_seconds += time.perf_counter() - start
    selected = history.choose(scores, vision)
    union = sorted(set().union(*selected.values()))
    lookup = {i: j for j, i in enumerate(union)}
    positions = {g: [lookup[i] for i in ids] for g, ids in selected.items()}
    return Window(index, tokens[0, union].cpu(), positions)


def evaluate(reader, video, items, history=None):
    start = time.perf_counter()
    memory = engine.Memory(video)
    history = history or History(video)
    frames, rows = [], []
    index = 0
    partial = None

    def answer_before(stamp):
        nonlocal partial
        while len(rows) < len(items) and items[len(rows)]["time"] < stamp:
            q = items[len(rows)]
            if frames and partial is None:
                partial = encode(reader, frames, history, index)
            windows = memory.read(partial)
            predictions = {g: reader.answer(q, windows, g) for g in history.groups}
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
            memory.append(encode(reader, frames, history, index))
            frames.clear()
            index += 1
    answer_before(float("inf"))
    return dict(video=video, questions=rows, diagnostics=history.diagnostics(),
                seconds=time.perf_counter()-start, torch=str(torch.__version__),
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
    reader = None
    for video in run.videos:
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
            if reader is None:
                reader = engine.Reader()
            print(f"开始 {video}", flush=True)
            error = path.with_suffix(".error")
            try:
                record = evaluate(reader, video, run.items[video])
                record["run"] = run.identity
                save(path, run.validate(video, record))
            except Exception:
                error.write_text(traceback.format_exc())
                print(f"失败 {video}，详见 {error}", flush=True)
                traceback.print_exc()
                continue
            error.unlink(missing_ok=True)
            print(f"完成 {video}，{record['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
