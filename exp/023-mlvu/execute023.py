"""One end-of-video write pass. Read the same clip independently with all three layouts."""
import hashlib
import os
import struct
import subprocess
import sys
import traceback

import numpy as np

from plan023 import (ARMS, DATA, HERE, OURS, dl, fingerprint, layout_stats, locations, ovo,
                     require, save, validate)
from execute014 import MIN_FREE, YieldGPU, auto_frames, candidates, load_model


def inputs(state):
    import torch
    windows = state.memory.read(state.partial)
    points = [x for w in windows for x in w.positions]
    views = locations(points, state.seen)
    # The recent-only arm has no reference to selected vectors. Sparse has no dense tail.
    full, _ = state.read()
    grids = dict(full=full, recent3=state.recent.flatten(0, 1),
                 sparse=torch.cat([w.embeddings for w in windows]))
    cutoff = max(state.seen-3, 0)*196
    order = sum(x < cutoff for x in points)
    require(torch.equal(full[:order], grids["sparse"][:order])
            and torch.equal(full[order:], grids["recent3"]), "014 dense/sparse union drift")
    return points, views, grids


def answer(backend, q, views, grids, index):
    """012 E allows the sparse-only view to end earlier if the last frame got no quota."""
    import torch
    from plan012 import study
    from cues import insertion_order
    from readout import assemble

    model = backend.model
    before, after = study.split_prompt(backend.tokenizer, backend.template, model.config.video_token_index,
                                       ovo.prompt(q), study.VARIANTS["D"]["system"])
    embed = model.get_input_embeddings()
    text = embed(torch.tensor([before+after], device=model.device))
    labels = ovo.letters(q)
    reads = {}
    start = index % len(ARMS)
    for arm in ARMS[start:] + ARMS[:start]:
        ids = np.asarray(views[arm]) // 196
        visual = grids[arm].to(model.device)
        require(len(visual) == len(ids), "Visual grid mismatch")
        starts = (np.flatnonzero(ids[1:] != ids[:-1])+1).tolist()
        if starts:
            extra, order = insertion_order(len(visual), [(i, backend.lf) for i in starts])
            marks = embed(torch.tensor(extra, device=model.device))
            visual = torch.cat((visual, marks)).index_select(0, torch.tensor(order, device=model.device))
        x = assemble(text, len(before), visual[None], model, include_newline=False)
        lm = model.language_model
        hidden = lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1]
        logits = lm.lm_head(hidden)[0, backend.labels[:len(labels)]].float().tolist()
        reads[arm] = dict(prediction=study.choice(labels, logits), logits=logits, input_tokens=x.shape[1])
    return reads, len(before)+len(after)


def run_video(run, backend, monitor, key, questions, index):
    import torch
    from verify014 import build
    path = DATA/questions[0]["path"]
    before = path.stat()
    backend.release()
    monitor.begin()
    backend.reset("MLVU/"+key)
    trace, info = hashlib.sha256(), {}
    pending = []
    n, last = 0, -1.
    for stamp, frame in auto_frames(path, float("inf"), info):
        require(stamp >= last, f"Out-of-order timestamp: {key}")
        pending.append(frame.to_image().convert("RGB"))
        trace.update(struct.pack("<d", stamp))
        n, last = n+1, stamp
        if len(pending) == 16:
            backend.write(pending)
            pending.clear()
    if pending:
        backend.write(pending)
    require(n == backend.state.seen and n > 0, f"No complete video read: {key}")
    after = path.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), f"Source changed: {key}")
    points, views, grids = inputs(backend.state)
    answers = []
    for i, q in enumerate(questions):
        # Neither the label nor the task name ever enters answer().
        prompt = {field:q[field] for field in ("id", "text", "options")}
        reads, tokens = answer(backend, prompt, views, grids, index+i)
        for read in reads.values():
            read["correct"] = read["prediction"] == q["answer"]
        answers.append(dict(id=q["id"], source=q["source"], options=len(q["options"]),
                            blank_options=q["blank_options"],
                            duplicate_answer=q["duplicate_answer"], text_tokens=tokens, reads=reads))
    monitor.check()
    row = dict(key=key, run=run.identity, frames=n, last_pts=last, trace=trace.hexdigest(),
               positions_sha256=fingerprint(points), layout=layout_stats(views), questions=answers,
               gpu=torch.cuda.get_device_name(), gpu_index=os.environ["GPU_INDEX"],
               gpu_class=monitor.gpu_class, torch=str(torch.__version__), av=build()["av"], decoder=info)
    validate(row, key, points, run.identity, questions)
    row["positions"] = points
    save(run.checkpoint(key), row)


def worker(run, groups):
    import fcntl
    import torch
    job = dict(index=os.environ["GPU_INDEX"], uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    backend = None
    try:
        with torch.inference_mode():
            for index, (key, qs) in enumerate(groups.items()):
                path = run.checkpoint(key)
                if path.exists():
                    continue
                if backend is None:
                    backend, monitor = load_model(run, OURS, job)
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.exists():
                        continue
                    error = path.with_suffix(".error")
                    try:
                        dl.check_space(run.root, 2**20, 2**30)
                        run_video(run, backend, monitor, key, qs, index)
                        error.unlink(missing_ok=True)
                        print(run.batch, index, key[:12], len(qs), "questions saved")
                    except Exception:
                        error.write_text(traceback.format_exc(), encoding="utf8")
                        raise
    except (YieldGPU, torch.cuda.OutOfMemoryError) as exc:
        print("Yielded GPU", exc)
        raise SystemExit(75)


def dispatch(run, groups):
    (run.root/"videos").mkdir(exist_ok=True, parents=True)
    cap = min(int(os.getenv("MAX_GPUS", "4")), max(1, (os.cpu_count() or 1)//8))
    require(cap > 0, "Invalid GPU limit")
    for attempt in range(2):
        remaining = sum(not run.checkpoint(k).exists() for k in groups)
        if not remaining:
            return
        jobs, snapshots = candidates()
        jobs = [j for j in jobs if all(s[j["index"]]["free"] >= MIN_FREE for s in snapshots)]
        if attempt and any(j["tier"] == "idle" for j in jobs):
            jobs = [j for j in jobs if j["tier"] == "idle"]
        require(jobs, "No eligible A100 with 29 GiB free. Restart to resume.")
        children = {}
        for job in jobs[:min(remaining, cap)]:
            i = job["index"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                       GPU_TIER=job["tier"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            env.pop("HF_TOKEN", None)
            log = run.root/f"gpu-{i}.log"
            cmd = [sys.executable, "-u", str(HERE/"main023.py"), "worker", run.cfg["code"], run.batch]
            with log.open("a") as out:
                children[i] = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
            print(f"023 batch {run.batch} GPU {i} PID {children[i].pid} -> {log}")
        for i, child in children.items():
            if child.wait():
                print((run.root/f"gpu-{i}.log").read_text(errors="replace")[-1500:])
    require(all(run.checkpoint(k).is_file() for k in groups), f"Missing videos. Check {run.root}")
