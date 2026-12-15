"""One official upstream per process. All write paths accept images only."""
from contextlib import contextmanager, redirect_stdout
import io
import sys
from time import perf_counter

import numpy as np
import torch
import transformers

from protocol import CHUNK, MODEL, OURS, PARAMS, letters, prompt, require, sources


def now():
    torch.cuda.synchronize()
    return perf_counter()


def pixels(model, frames):
    values = model.processor.video_processor(frames, return_tensors="pt").pixel_values_videos
    return values.to(model.device, model.dtype)


class Backend:
    def __init__(self, model):
        self.model = model.eval()
        self.tokenizer = model.processor.tokenizer
        require(model.dtype == torch.float16 and model.device.type == "cuda"
                and all(p.device == model.device for p in model.parameters()), "Expected one FP16 GPU")
        self.labels = []
        for letter in "ABCDE":
            ids = self.tokenizer.encode(letter, add_special_tokens=False)
            require(len(ids) == 1, f"Not a single token: {letter}")
            self.labels.append(ids[0])

    def release(self):
        self.model.clear_cache()

    def reset(self, video):
        self.model.encode_init_prompt()
        self.kv_s = 0.
        self.compression_s = None

    def read_stats(self):
        return {}

    def format_prompt(self, text):
        return self.model.get_prompt(text)

    def answer(self, q):
        require(2 <= len(q["options"]) <= len(self.labels), "Unsupported option count")
        question = {"question": q["text"], "prompt": self.format_prompt(prompt(q))}
        logits = self.first_logits(question)
        allowed = logits[self.labels[:len(letters(q))]].float()
        require(torch.isfinite(allowed).all().item(), f"Non-finite logits: {q['id']}")
        return letters(q)[int(allowed.argmax().item())]

    def first_logits(self, question):
        # ReKV and MuKV each run one query forward, then one answer forward.
        # Keep their retrieval and reranking intact, bypass free-text parsing.
        outputs = []

        def capture(module, args, result):
            outputs.append(result.logits[0, -1].detach().clone())

        hook = self.model.language_model.register_forward_hook(capture)
        try:
            with redirect_stdout(io.StringIO()):
                self.model.question_answering(question, max_new_tokens=1)
        finally:
            hook.remove()
        require(len(outputs) == 2, "Upstream retrieval/answer API changed")
        return outputs[-1]


class ReKV(Backend):
    def __init__(self):
        from model import llava_onevision_rekv as upstream
        patch = upstream.patch_hf

        def patch_446(lm, **kwargs):
            # New Qwen2RotaryEmbedding exposes these through config.
            attn = lm.model.layers[0].self_attn
            attn.rotary_emb.base = lm.config.rope_theta
            attn.rotary_emb.dim = attn.head_dim
            return patch(lm, **kwargs)

        upstream.patch_hf = patch_446
        try:
            model, _ = upstream.load_model(str(MODEL), **PARAMS["rekv"])
        finally:
            upstream.patch_hf = patch
        super().__init__(model)

    def write(self, frames):
        m = self.model
        features = m._get_video_features(pixels(m, frames))
        require(features.shape[1] == len(frames) * 196 <= m.n_local, "Unexpected ReKV chunk")
        start = now()
        m.kv_cache = m.language_model(inputs_embeds=features, past_key_values=m.kv_cache,
                                     use_cache=True, return_dict=True).past_key_values
        self.kv_s += now() - start


@contextmanager
def measure_prefill(lm):
    """Subtract only the actual MuKV language-model calls inside the compression loop."""
    timings = []

    def begin(*args):
        timings.append(now())

    def end(*args):
        timings[-1] = now() - timings[-1]

    pre = lm.register_forward_pre_hook(begin)
    post = lm.register_forward_hook(end)
    try:
        yield timings
    finally:
        pre.remove()
        post.remove()


class MuKV(Backend):
    def __init__(self):
        from model import mukv_rerank
        model, _ = mukv_rerank.load_model(str(MODEL), **PARAMS["mukv"])
        super().__init__(model)

    def release(self):
        self.pending = None
        super().release()

    def reset(self, video):
        super().reset(video)
        self.pending = None
        self.compression_s = 0.

    def write(self, frames):
        m = self.model
        features = m._get_video_features(pixels(m, frames))
        require(features.shape[1] == len(frames) * 196, "Unexpected MuKV grid")
        start = now()
        # Upstream floors the number of blocks per call. Carry 1-3 residual
        # frames to the next call, so a question never discards a segment.
        with measure_prefill(m.language_model) as forwards:
            for size in (49, 196):
                m._encode_granularity_chunk_with_compression(features, size)
            segment = features if self.pending is None else torch.cat((self.pending, features), dim=1)
            end = segment.shape[1] // 784 * 784
            if end:
                m._encode_granularity_chunk_with_compression(segment[:, :end].contiguous(), 784)
            self.pending = segment[:, end:].clone() if end < segment.shape[1] else None
        elapsed = now() - start
        require(len(forwards) == len(frames) * 5 + end // 784, "Missing MuKV block forward")
        self.kv_s += elapsed
        self.compression_s += elapsed - sum(forwards)


def bridge_hermes(upstream, m):
    """Translate old seq_len RoPE calls and honor each layer's logical positions on HF 4.46."""
    rope = m.language_model.model.rotary_emb

    def legacy_table(x, seq_len):
        ids = torch.arange(seq_len, device=x.device).unsqueeze(0)
        cos, sin = rope(x, ids)
        return cos[0], sin[0]

    def selected(llm, seq_len, ids, dtype, device):
        # HERMES uses this during eviction and summary-token rerotation.
        return rope(torch.empty((), dtype=dtype, device=device), ids.view(1, -1))

    upstream._get_rotary_module = lambda llm: legacy_table
    upstream.compute_cos_sin_for_positions = selected

    def update_embeddings(layer, args, kwargs):
        # The upstream hook has just replaced position_ids. HF also passes
        # shared precomputed cos/sin, which otherwise override these positions.
        if m._layer_position_ids:
            kwargs["position_embeddings"] = rope(args[0], kwargs["position_ids"])
        return args, kwargs

    for layer in m.language_model.model.layers:
        layer.register_forward_pre_hook(update_embeddings, with_kwargs=True)


class Hermes(Backend):
    def __init__(self):
        from inference import llavaov_hermes as upstream
        # HF has a shared position_ids-based module instead of per-layer seq_len tables.
        cls = upstream.LlavaOneVision_Hermes
        original = cls._patch_rotary_embeddings
        cls._patch_rotary_embeddings = lambda self: None
        try:
            m, _ = upstream.load_model(str(MODEL), **PARAMS["hermes"])
        finally:
            cls._patch_rotary_embeddings = original
        require(m.language_model.config._attn_implementation == "sdpa", "HERMES needs SDPA")
        bridge_hermes(upstream, m)
        super().__init__(m)

    def release(self):
        self.view = None
        super().release()

    def reset(self, video):
        self.model.token_activity_cache = [None] * self.model.num_layers
        self.model._layer_position_ids.clear()
        super().reset(video)
        self.compression_s = 0.
        self.seen = 0
        self.view = None

    def write(self, frames):
        m = self.model
        # Preserve the author's encode_video_chunk, including its position bookkeeping.
        self.view = None
        chunk = torch.from_numpy(np.stack([np.asarray(f) for f in frames]))
        original = m.get_video_features
        marks = []

        def features(x):
            result = original(x)
            require(result.shape[1] == len(frames) * 196, "Unexpected HERMES grid")
            marks.append(now())
            return result

        m.get_video_features = features
        try:
            m.encode_video_chunk(chunk)
        finally:
            del m.get_video_features
        self.seen += len(frames)
        start = now()
        # Compress a partial prefix for immediate reading only. Preserve the
        # original KV for the next write so questions cannot move the boundaries.
        preview = self.seen % CHUNK != 0
        if preview:
            saved = m.kv_cache, m._position_ids_cache, m.token_activity_cache
            m._position_ids_cache = list(m._position_ids_cache)
            m.token_activity_cache = [t.clone() if t is not None else None for t in m.token_activity_cache]
        try:
            with redirect_stdout(io.StringIO()):
                m.predict_and_compress()
            self.view = m.kv_cache, m._get_next_start_pos_per_layer()
        finally:
            if preview:
                m.kv_cache, m._position_ids_cache, m.token_activity_cache = saved
        end = now()
        self.compression_s += end - start
        self.kv_s += end - marks[0]

    def first_logits(self, question):
        m = self.model
        # HF 4.46 converts the legacy list to a fresh DynamicCache on each read.
        cache, starts = self.view
        try:
            ids = self.tokenizer(question["prompt"], return_tensors="pt").input_ids.to(m.device)
            for i, start in enumerate(starts):
                m._layer_position_ids[i] = m._build_position_ids(start, ids.shape[1], 1)
            result = m.language_model(input_ids=ids, past_key_values=cache, use_cache=True,
                                      position_ids=m._layer_position_ids[0], return_dict=True)
            return result.logits[0, -1]
        finally:
            m._layer_position_ids.clear()


def load(method):
    require(torch.__version__.split("+")[0] == "2.4.1" and transformers.__version__ == "4.46.3",
            "Please run scripts/setup-env.sh to restore the pinned runtime")
    if method in OURS:
        from ours import Ours
        return Ours(method)
    sys.path.insert(0, str(sources(method)))
    import logzero
    logzero.loglevel(30)
    return {"rekv": ReKV, "hermes": Hermes, "mukv": MuKV}[method]()
