"""Isolate four-frame scoring, host selection and persistent selection state."""
from copy import deepcopy
import importlib.util
from time import perf_counter_ns
import tracemalloc

import numpy as np

from plan022 import (ANCHORS, BLOCK, BUDGET, CELLS, FILLERS, HERE, METHODS, SCORERS,
                     WINDOW, ovo, require)
from policies import global_quota, oldest, permutation, select_anchors, temporal_scores

# Reuse 003's visual comparators without shadowing 006's policies.py.
spec = importlib.util.spec_from_file_location("visual003", HERE.parent/"003-visual-history/policies.py")
visual003 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visual003)


def rotate(items, offset):
    k = offset % len(items)
    return items[k:] + items[:k]


def rank(scores):
    """Exactly the two stable sorts used by 006 E, including tied scores."""
    require(scores.ndim == 2 and scores.shape[1] == CELLS and np.isfinite(scores).all(),
            "Invalid score grid")
    aq, sq = global_quota(scores)
    anchors = select_anchors(scores, aq)
    ids = [f * CELLS + int(i) for f, positions in enumerate(anchors) for i in positions]
    return anchors, sq, ids


def fill(kind, state, video, start, ranked, features=None):
    anchors, sq, ids = ranked
    extra = []
    for f, cells in enumerate(anchors):
        stamp = start + f
        order = permutation(video, ovo.SEED, stamp)
        if kind == "sweep":
            more = oldest(state, cells, sq[f], order, stamp)
        elif kind == "random":
            valid = np.ones(CELLS, dtype=bool)
            valid[cells] = False
            more = order[valid[order]][:sq[f]]
        else:
            more, _, _ = state.step(features[f], cells, sq[f], stamp, order, None)
        extra.extend((f * CELLS + more).tolist())
    return sorted(ids + extra), extra


def trace_cpu(fn):
    """Optional untimed probe of incremental, traceable Python/NumPy allocations."""
    if tracemalloc.is_tracing():
        return None
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        fn()
        return max(0, tracemalloc.get_traced_memory()[1] - before)
    finally:
        tracemalloc.stop()


def nbytes(x):
    return int(x.nbytes) if isinstance(x, np.ndarray) else x.numel() * x.element_size()


class TorchOps:
    def __init__(self, backend):
        import torch
        self.torch = torch
        self.model = backend.model
        self.lm = self.model.language_model
        # The same question-free video prefix as 017. It is fixed, not history.
        ids = backend.format_prompt("")
        split = ids.index(self.model.config.video_token_index)
        self.prefix = self.lm.get_input_embeddings()(torch.tensor([ids[:split]], device=self.model.device))

    def begin(self):
        gpu = self.torch.cuda
        gpu.synchronize()
        before = gpu.memory_allocated()
        gpu.reset_peak_memory_stats()
        return before

    def peak(self, before):
        return self.torch.cuda.max_memory_allocated() - before

    def visual(self, raw, previous):
        unit = self.torch.nn.functional.normalize(self.model.apply_pooling(raw).float(), dim=-1)
        scores = temporal_scores(unit, previous)
        nxt = unit[-1].clone() if len(unit) == WINDOW else previous
        return scores.cpu().numpy(), unit, nxt

    def keydiff(self, projected):
        # 016/017: last-layer post-RoPE visual keys, raw mean per KV head.
        tokens = projected.flatten(0, 1).unsqueeze(0)
        inputs = self.torch.cat((self.prefix, tokens), dim=1)
        out = self.lm.model(inputs_embeds=inputs, use_cache=True, return_dict=True)
        keys = out.past_key_values[-1][0]
        require(keys.ndim == 4 and keys.shape[0] == 1 and keys.shape[2] == inputs.shape[1], "Bad key shape")
        k = keys[0, :, -tokens.shape[1]:, :].float()
        cos = self.torch.nn.functional.cosine_similarity(k, k.mean(1, keepdim=True), dim=-1, eps=1e-8)
        return (-cos.mean(0)).reshape(len(projected), CELLS).cpu().numpy()

    @staticmethod
    def host(unit):
        return unit.cpu().numpy()


class Profile:
    def __init__(self, ops, video, index, dim):
        self.ops, self.video, self.index, self.dim = ops, video, index, dim
        self.windows = 0
        self.previous = None
        self.states = dict(sweep=np.full(CELLS, -1, dtype=np.int64), random=None,
                           same=visual003.Policy("same", dim), local=visual003.Policy("local", dim))
        self.measurements = {m:[] for m in METHODS}
        self.cells = {m:set() for m in FILLERS}
        self.coverage = {m:[] for m in FILLERS}
        self.previews = []
        self.host_probe = {}

    @property
    def start(self):
        return self.windows * WINDOW

    def preview(self, raw):
        require(0 < len(raw) < WINDOW, "Invalid preview")
        scores, _, _ = self.ops.visual(raw, self.previous)
        ids, _ = fill("sweep", self.states["sweep"].copy(), self.video, self.start, rank(scores))
        self.previews.append(self.start + len(raw))
        return ids

    def complete(self, raw, projected):
        require(len(raw) == len(projected) == WINDOW, "Expected four frames")
        offset = self.index + self.windows
        ranked = unit = None
        maps = {}
        for name in rotate(SCORERS, offset):
            before = self.ops.begin()
            t0 = perf_counter_ns()
            if name == "anchor":
                scores, unit, self.previous = self.ops.visual(raw, self.previous)
            else:
                scores = self.ops.keydiff(projected)
            # Both scorers return CPU arrays via a blocking GPU -> CPU copy.
            t1 = perf_counter_ns()
            choice = rank(scores)
            t2 = perf_counter_ns()
            self.measurements[name].append([t1-t0, t2-t1, self.ops.peak(before), nbytes(scores)])
            require(len(choice[2]) == ANCHORS and sum(choice[1]) == BUDGET-ANCHORS, "Bad quotas")
            if name == "anchor":
                ranked = choice
            maps[name] = scores

        if self.start == BLOCK:
            self.probe(maps, ranked, unit)
        for kind in rotate(FILLERS, offset):
            state = self.states[kind]
            host = None
            before = self.ops.begin()
            if kind in ("same", "local"):
                t0 = perf_counter_ns()
                host = self.ops.host(unit)
                t1 = perf_counter_ns()
            else:
                t0 = t1 = perf_counter_ns()
            ids, extra = fill(kind, state, self.video, self.start, ranked, host)
            t2 = perf_counter_ns()
            self.measurements[kind].append([t1-t0, t2-t1, self.ops.peak(before),
                                             0 if host is None else nbytes(host)])
            require(len(set(ids)) == len(ids) == BUDGET and len(extra) == BUDGET-ANCHORS
                    and np.array_equal(np.bincount(np.asarray(extra)//CELLS, minlength=WINDOW), ranked[1]),
                    f"{kind}: changed budget or per-frame allocation")
            if kind == "sweep":
                selected = ids
            self.cells[kind].update(p % CELLS for p in extra)
            if (self.start + WINDOW) % BLOCK == 0:
                self.coverage[kind].append(len(self.cells[kind]))
                self.cells[kind].clear()
        self.windows += 1
        return selected

    def probe(self, maps, ranked, unit):
        # A fifth-window sample, using independent copies of the histories.
        # Host feature buffers are inputs to the CPU stage and counted separately.
        try:
            host = self.ops.host(unit)
            for key in SCORERS:
                self.host_probe[key] = trace_cpu(lambda: rank(maps[key]))
            for key in FILLERS:
                state = deepcopy(self.states[key])
                self.host_probe[key] = trace_cpu(lambda: fill(key, state, self.video, self.start, ranked, host))
        except (RuntimeError, MemoryError) as exc:
            print("Optional host allocation probe skipped:", exc, flush=True)

    def summary(self):
        states = {}
        for key in METHODS:
            cpu = 0
            if key == "sweep":
                cpu = nbytes(self.states[key])
            elif key in ("same", "local"):
                cpu = self.states[key].history_bytes()
            states[key] = dict(cpu=cpu,
                               gpu=nbytes(self.previous) if key == "anchor" and self.previous is not None else 0,
                               fixed_prefix_gpu=nbytes(self.ops.prefix) if key == "keydiff" else 0)
        return dict(windows=self.windows, previews=self.previews, dim=self.dim, state_bytes=states,
                    host_probe=self.host_probe, measurements=self.measurements, coverage=self.coverage)
