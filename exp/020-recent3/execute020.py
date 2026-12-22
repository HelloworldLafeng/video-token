"""Replay only R=0. 012's LF readout permits a sparse last frame in this arm."""
import os
import subprocess
import sys
import traceback

import numpy as np

from plan020 import BUDGET, HERE, OURS, ovo, require, save, study as prompt
from execute019 import BudgetBackend
from execute014 import MIN_FREE, YieldGPU, assigned, candidates, load_model, measure
from cues import frame_ids, insertion_order


def sparse_boundaries(state, length):
    frames = frame_ids(state)
    # A frame with no allocated position is absent even when it is the last one.
    require(state.keep == 0 and state.recent is None and len(frames) == length > 0
            and 0 <= frames[0] <= frames[-1] < state.seen and (frames[1:] >= frames[:-1]).all(),
            "Bad sparse frame layout")
    return (np.flatnonzero(frames[1:] != frames[:-1]) + 1).tolist()


class SparseBackend(BudgetBackend):
    def __init__(self, backend):
        super().__init__(backend, BUDGET)
        backend.keep = 0

    def answer(self, q):
        import torch
        from readout import assemble

        model = self.model
        labels = ovo.letters(q)
        require(2 <= len(labels) <= len(self.labels), "Unexpected option count")
        text = ovo.prompt(q)
        hidden, self.backend.stats = self.state.read()
        visual = hidden.to(model.device)
        before, after = prompt.split_prompt(self.tokenizer, self.template, model.config.video_token_index,
                                           text, prompt.VARIANTS["D"]["system"])
        ids = torch.tensor([before + after], device=model.device)
        embed = model.get_input_embeddings()
        embeddings = embed(ids)

        starts = sparse_boundaries(self.state, len(visual))
        if starts:
            extra, order = insertion_order(len(visual), [(i, self.lf) for i in starts])
            marks = embed(torch.tensor(extra, device=model.device))
            visual = torch.cat((visual, marks)).index_select(0, torch.tensor(order, device=model.device))
        inputs = assemble(embeddings, len(before), visual[None], model, include_newline=False)
        lm = model.language_model
        last = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        self.backend.forwards += 1
        logits = lm.lm_head(last)[0, self.labels[:len(labels)]].float().tolist()
        self.backend.stats.update(logits=logits, nonempty_frames=len(starts)+1, added=len(starts),
                          inputs=len(visual), input_tokens=inputs.shape[1])
        return prompt.choice(labels, logits)


def worker(study):
    import fcntl
    import torch
    run = study.run
    job = dict(index=os.environ["GPU_INDEX"], uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    order = assigned(run, job, os.environ["RESERVE_PANEL"] == "1")
    backend = None
    try:
        with torch.inference_mode():
            for i in order:
                path = run.path(OURS, i)
                if path.exists():
                    continue
                if backend is None:
                    model, monitor = load_model(run, OURS, job)
                    backend = SparseBackend(model)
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
                        row = measure(run, OURS, i, job, backend, monitor)
                        history = backend.state.history
                        row.update(budget=BUDGET, recent_frames=0, counts_by_frame=history.by_frame["time"].tolist(),
                                   selection_calls=history.calls)
                        save(path, study.check_row(i, row))
                        error.unlink(missing_ok=True)
                        print(f"020 B=16 R=0 video={i} frames={row['frames']} wall={row['wall_s']:.3f}s")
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
    run = study.run
    for attempt in range(2):
        pending = set(run.missing(OURS))
        if not pending:
            break
        jobs, snapshots = candidates()
        jobs = [j for j in jobs if all(s[j["index"]]["free"] >= MIN_FREE for s in snapshots)]
        if attempt and any(j["tier"] == "idle" for j in jobs):
            jobs = [j for j in jobs if j["tier"] == "idle"]
        require(jobs, "No eligible A100 with 29 GiB free. Resume when available.")
        reserve = any(j["tier"] == "idle" for j in jobs)
        print(f"020 B=16 R=0, pass {attempt+1}, {len(pending)} pending", flush=True)
        children = {}
        for job in jobs[:min(cap, len(pending))]:
            if not pending.intersection(assigned(run, job, reserve)):
                continue
            i = job["index"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                       GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
            log = run.root / f"gpu-{i}.log"
            cmd = [sys.executable, "-u", str(HERE/"main020.py"), "worker", study.config["code"]]
            with log.open("a") as stream:
                children[i] = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print(f"GPU {i} {job['tier']} PID {children[i].pid} -> {log}", flush=True)
        codes = {i: child.wait() for i, child in children.items()}
        save(run.root/f"launch-{os.getpid()}-{attempt}.json", dict(jobs=jobs, snapshots=snapshots, exits=codes))
        print("GPU exits", codes, "remaining", len(run.missing(OURS)), flush=True)
        for i, code in codes.items():
            if code:
                with (run.root/f"gpu-{i}.log").open(encoding="utf8", errors="replace") as f:
                    print("".join(f.readlines()[-12:]))
    require(not run.missing(OURS), f"Incomplete 020, see {run.root}")
