"""006 E on the 007 stream. The optional full-frame cache never participates in selection."""
from bisect import bisect_left
from dataclasses import dataclass
import json
import sys

import numpy as np
import torch
from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

from adapters import Backend, now, pixels
from protocol import HERE, MODEL, OUR_PARAMS, PARAMS, SEED, digest, require

sys.path[:0] = [str(HERE.parent / "001-anchor-context"), str(HERE.parent / "006-budget-allocation")]
try:
    from engine import MAX_WINDOWS, Memory
    from policies import ANCHORS, BUDGET, CELLS, WINDOW, History
finally:
    del sys.path[:2]


@dataclass
class Window:
    index: int
    positions: list[int]  # Absolute position = sample index * 196 + raster cell.
    embeddings: torch.Tensor


class VisualMemory:
    def __init__(self, video, recent_frames):
        self.keep = recent_frames
        self.history = History(video, ("time_time",), (SEED,))
        self.memory = Memory(video)
        self.partial = None
        self.pending = None
        self.recent = None
        self.seen = 0

    def select(self, unit, projected):
        """Commit four-frame windows. Replay any previously previewed tail exactly once."""
        if self.pending is not None:
            u, p = self.pending
            unit = torch.cat((u, unit))
            projected = torch.cat((p, projected))
        self.pending = self.partial = None
        for start in range(0, len(unit), WINDOW):
            chunk = unit[start:start + WINDOW]
            grid = projected[start:start + WINDOW]
            offset = self.history.frame
            # History only calls vision_factory for 006 E and mutates state only on full windows.
            selected = self.history.choose(len(chunk), None, lambda: chunk)[self.history.groups[0]]
            positions = [offset * CELLS + i for i in selected]
            window = Window(offset // WINDOW, positions, grid.flatten(0, 1)[selected].cpu())
            if len(chunk) == WINDOW:
                self.memory.append(window)
            else:
                self.partial = window
                self.pending = chunk.clone(), grid.clone()

    def write(self, unit, projected):
        require(len(unit) == len(projected) > 0 and unit.shape[1] == projected.shape[1] == CELLS,
                "Unexpected 006 feature grid")
        self.select(unit, projected)
        self.seen += len(projected)
        if self.keep:
            # Only new samples enter this cache, never the replayed tail.
            fresh = projected[-self.keep:].cpu()
            if self.recent is not None and len(fresh) < self.keep:
                remaining = self.keep - len(fresh)
                fresh = torch.cat((self.recent[-remaining:], fresh))
            self.recent = fresh

    def read(self):
        windows = self.memory.read(self.partial)
        base = [pos for w in windows for pos in w.positions]
        # A previous window may be absent from the hash sample. Keep sparse
        # rows before the cutoff, then read each full recent grid exactly once.
        cutoff = max(0, self.seen - self.keep) * CELLS
        pieces = [w.embeddings[:bisect_left(w.positions, cutoff)] for w in windows]
        if self.recent is not None:
            pieces.append(self.recent.flatten(0, 1))
        visual = torch.cat(pieces)
        stats = dict(base_tokens=len(base), extra_tokens=len(visual) - len(base),
                     visual_tokens=len(visual),
                     base_positions_sha256=digest(np.asarray(base, dtype="<i8").tobytes()))
        return visual, stats


class Ours(Backend):
    def __init__(self, method):
        require((WINDOW, CELLS, ANCHORS, BUDGET, MAX_WINDOWS) ==
                tuple(OUR_PARAMS[k] for k in ("window", "cells", "anchors", "budget", "max_windows")),
                "006 selection or 001 memory parameters changed")
        self.keep = PARAMS[method]["recent_frames"]
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            str(MODEL), local_files_only=True, torch_dtype=torch.float16,
            low_cpu_mem_usage=True, attn_implementation="sdpa").to("cuda").requires_grad_(False)
        model.processor = LlavaOnevisionProcessor.from_pretrained(str(MODEL), local_files_only=True)
        super().__init__(model)
        self.template = json.loads((MODEL / "chat_template.json").read_text())["chat_template"]

    def release(self):
        self.state = self.stats = None
        torch.cuda.empty_cache()

    def reset(self, video):
        self.state = VisualMemory(video, self.keep)
        self.stats = None
        self.kv_s = self.compression_s = 0.

    def write(self, frames):
        m = self.model
        x = pixels(m, frames).flatten(0, 1)
        raw = m.vision_tower(x, output_hidden_states=True).hidden_states[m.config.vision_feature_layer]
        projected = m.apply_pooling(m.multi_modal_projector(raw))
        start = now()
        unit = torch.nn.functional.normalize(m.apply_pooling(raw).float(), dim=-1)
        self.state.write(unit, projected)
        self.kv_s += now() - start
        # All work after projection is selection and memory maintenance. No LLM prefill.
        self.compression_s = self.kv_s

    def format_prompt(self, text):
        # Use the same video sentinel and newline placement as 006 for both arms.
        chat = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
        return self.tokenizer.apply_chat_template(chat, chat_template=self.template,
                                                   tokenize=True, add_generation_prompt=True)

    def first_logits(self, question):
        m = self.model
        ids = question["prompt"]
        split = ids.index(m.config.video_token_index)
        text_ids = ids[:split] + ids[split + 1:]
        text = m.get_input_embeddings()(torch.tensor([text_ids], device=m.device))
        visual, self.stats = self.state.read()
        inputs = torch.cat((text[:, :split], visual[None].to(m.device),
                            m.image_newline.view(1, 1, -1), text[:, split:]), dim=1)
        lm = m.language_model
        hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        return lm.lm_head(hidden)[0]

    def read_stats(self):
        return self.stats
