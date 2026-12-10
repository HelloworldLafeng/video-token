"""Frozen OneVision feature extraction and causal, question-blind visual memory."""
import hashlib
import json
import math
from dataclasses import dataclass

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, LlavaOnevisionForConditionalGeneration

from data import MODEL
from selection import BUDGET, CELLS, GROUPS, select

FPS, WINDOW, MAX_WINDOWS = 2, 4, 64


def seed_for(video, window):
    key = f"001:42:{video}:{window}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def sampled_frames(path):
    """First actually arrived frame at/after each fixed 0.5s tick. Keep its real PTS."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time * stream.time_base if stream.start_time is not None else None
        tick = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing video timestamp: {path}")
            stamp = frame.pts * frame.time_base
            if origin is None:
                origin = stamp
            seconds = float(stamp - origin)
            if seconds + 1e-9 < tick / FPS:
                continue
            yield seconds, frame
            tick = math.floor((seconds + 1e-9) * FPS) + 1


@dataclass
class WindowResult:
    index: int
    embeddings: torch.Tensor
    positions: dict
    supports: dict
    costs: dict


class Memory:
    """Keep latest window plus a bounded deterministic sample of earlier windows."""
    def __init__(self, video):
        self.video = video
        self.older = []
        self.last = None

    def append(self, window):
        if self.last is not None:
            self.older.append(self.last)
            self.older.sort(key=lambda w: seed_for(self.video, w.index))
            del self.older[MAX_WINDOWS-1:]
        self.last = window

    def read(self, partial):
        if partial is not None:
            past = self.older + ([self.last] if self.last is not None else [])
            past = sorted(past, key=lambda w: seed_for(self.video, w.index))[:MAX_WINDOWS-1]
            windows = past + [partial]
        else:
            windows = self.older + ([self.last] if self.last is not None else [])
        if not windows:
            raise ValueError("Question timestamp precedes the first available video token")
        return sorted(windows, key=lambda w: w.index)


class Reader:
    def __init__(self):
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, torch_dtype=self.dtype, low_cpu_mem_usage=True,
            attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        self.lm = self.model.language_model
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.template = json.loads((MODEL / "chat_template.json").read_text())["chat_template"]
        cfg = json.loads((MODEL / "video_preprocessor_config.json").read_text())
        self.size = (cfg["size"]["width"], cfg["size"]["height"])
        self.resample = Image.Resampling(cfg["resample"])
        self.rescale = cfg["rescale_factor"]
        self.mean = torch.tensor(cfg["image_mean"], device=self.device)[:, None, None]
        self.std = torch.tensor(cfg["image_std"], device=self.device)[:, None, None]
        self.prefix, _ = self.prompt_parts("")
        self.prefix_embed = self.embed(self.prefix)

    def prompt_parts(self, text):
        chat = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
        ids = self.tokenizer.apply_chat_template(chat, chat_template=self.template,
                                                  tokenize=True, add_generation_prompt=True)
        split = ids.index(self.model.config.video_token_index)
        return ids[:split], ids[split+1:]

    def embed(self, ids):
        return self.lm.get_input_embeddings()(torch.tensor([ids], device=self.device))

    @torch.inference_mode()
    def vision_grid(self, frames):
        pixels = np.stack([np.asarray(f.resize(self.size, self.resample)) for f in frames])
        pixels = torch.from_numpy(pixels).to(self.device).permute(0, 3, 1, 2).float()
        pixels = ((pixels * self.rescale - self.mean) / self.std).to(self.dtype)
        return self.model.vision_tower(pixels, output_hidden_states=True).hidden_states[
            self.model.config.vision_feature_layer]

    @torch.inference_mode()
    def encode(self, frames, video, index):
        raw = self.vision_grid(frames)
        # Full SigLIP grid; apply the same pooling as the checkpoint's video forward.
        vision = self.model.apply_pooling(raw)
        projected = self.model.apply_pooling(self.model.multi_modal_projector(raw))
        assert projected.shape[1] == CELLS
        tokens = projected.flatten(0, 1).unsqueeze(0)
        output = self.lm.model(inputs_embeds=torch.cat((self.prefix_embed, tokens), dim=1),
                               use_cache=True, return_dict=True)
        keys = output.past_key_values[-1][0][0, :, -tokens.shape[1]:].float().mean(dim=0)
        keys = keys.reshape(len(frames), CELLS, -1)
        diff = torch.diff(keys, dim=1, prepend=keys[:, :1]).norm(dim=-1).flatten()
        indices, supports, costs = select(diff.cpu().numpy(), vision, seed_for(video, index))
        union = sorted(set().union(*indices.values()))
        compact = tokens[0, union].cpu()
        inv = {pos: i for i, pos in enumerate(union)}
        positions = {g: [inv[p] for p in indices[g]] for g in GROUPS}
        return WindowResult(index, compact, positions, supports, costs)

    @torch.inference_mode()
    def answer(self, q, windows, group):
        opts = []
        for i, option in enumerate(q["options"]):
            label = chr(65+i)
            text = option.strip()
            opts.append(text if text.startswith((label+".", label+")")) else f"{label}. {text}")
        prompt = q["text"] + "\n" + "\n".join(opts) + "\nAnswer with the option letter only."
        _, tail = self.prompt_parts(prompt)
        visual = torch.cat([w.embeddings[w.positions[group]] for w in windows]).to(self.device)
        inputs = torch.cat((self.prefix_embed, visual[None], self.model.image_newline.view(1, 1, -1),
                            self.embed(tail)), dim=1)
        hidden = self.lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        logits = self.lm.lm_head(hidden)[0].float()
        labels = [chr(65+i) for i in range(len(opts))]
        ids = [self.tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(v) != 1 for v in ids):
            raise ValueError(f"Expected single-token labels: {ids}")
        return labels[int(logits[[v[0] for v in ids]].argmax().item())]
