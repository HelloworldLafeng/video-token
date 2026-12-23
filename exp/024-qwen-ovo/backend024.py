"""Native paired Qwen video features and three causal memory paths."""
from contextlib import redirect_stdout
import io
import json
import logging
from time import perf_counter

from PIL import Image
import torch
import transformers
from transformers import AutoTokenizer, DynamicCache, Qwen2VLImageProcessor, Qwen2_5_VLForConditionalGeneration

from plan024 import CELLS, KV, MODEL, SIZE, grids, ovo, require, study, upstream
from memory024 import Flux, Vaster, layout_digest, pair_batch, suffix_start, visual_positions


def now():
    torch.cuda.synchronize()
    return perf_counter()


def text_positions(start, length, device):
    return torch.arange(start,start+length,device=device).view(1,1,-1).expand(3,1,-1)


def positions(index, prefix):
    return torch.stack(visual_positions(index,prefix))[:,None,:]


def as_cache(pairs):
    # DynamicCache updates its layer objects in place. Give every read private
    # layer objects; DynamicLayer appends with torch.cat, leaving source tensors intact.
    return DynamicCache.from_legacy_cache(tuple(pairs))


def get_model(method):
    import logzero
    logzero.loglevel(30)
    require(transformers.__version__ == "4.57.1", "Missing the 024 Transformers overlay")
    # Pinned 4.57.1 supports pre-sampled PIL video frames but warns on every
    # call about the v5 migration. Never include repeated log I/O in timing.
    logging.getLogger(Qwen2VLImageProcessor.__module__).addFilter(
        lambda record: not record.getMessage().startswith("`Qwen2VLImageProcessor` works only"))
    processor = Qwen2VLImageProcessor.from_pretrained(str(MODEL),local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    tokenizer.chat_template = json.loads((MODEL/"chat_template.json").read_text(encoding="utf8"))["chat_template"]
    if method == "hermes":
        from assets024 import load_hermes
        module = load_hermes()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL),local_files_only=True,use_safetensors=True,device_map={"":"cuda:0"},
        dtype=torch.float16,attn_implementation="sdpa").eval().requires_grad_(False)
    if method == "hermes":
        # Same class and loaded modules as upstream.load_model, with the common
        # local-only model loader and a shared video prefix instead of free generation.
        model.__class__ = module.QwenVL_Hermes
        module.Abstract_Hermes.__init__(model,tokenizer,[],KV)
        model.processor = type("Processor",(),{"tokenizer":tokenizer})()
        model.streaming = True
        model.sample_fps = 0.5
        model.num_layers = len(model.language_model.layers)
        model.short_term_ratio, model.long_term_ratio = 0.1, 0.3
        model.short_term_threshold = int(model.num_layers*0.1)
        model.long_term_threshold = int(model.num_layers*0.7)
        model._mrope_section = module._get_mrope_section(model.model)
        model._mrope_override = set()
        model._layer_position_ids, model._hook_handles = {}, []
        model._register_forward_hooks()
        # HF 4.57 shares RoPE tensors across layers. At text readout the
        # per-layer logical offsets can differ after summary insertion.
        def align(i):
            def update(layer, args, kwargs):
                if i in model._mrope_override:
                    kwargs["position_embeddings"] = model.language_model.rotary_emb(
                        args[0],model._layer_position_ids[i])
                return args,kwargs
            return update
        for i,layer in enumerate(model.language_model.layers):
            layer.register_forward_pre_hook(align(i),with_kwargs=True)
    return model,processor,tokenizer


class Hermes:
    """Use the author's Qwen pseudo queries, strict pruning, reindexing and folding."""
    def __init__(self, m, prefix):
        self.m = m
        m._position_ids_cache = [None]*m.num_layers
        m._layer_position_ids.clear()
        m.conv_history = []
        m.init_prompt_ids = prefix
        m.encode_init_prompt()
        self.prefix_len = prefix.shape[1]
        self.committed = self.snapshot()
        self.view = None
        self.start = 0

    def snapshot(self):
        return tuple(self.m.kv_cache), list(self.m._position_ids_cache)

    def append(self, x, odd, seen):
        # Only append new grids. Complete pairs keep their uncompressed KV until
        # the same 16-sample boundary as 014, independent of intervening reads.
        m = self.m
        self.view = None
        m.kv_cache = as_cache(self.committed[0])
        m._position_ids_cache = list(self.committed[1])
        m._layer_position_ids.clear()
        count = len(x)-int(odd)
        require(0 < len(x) <= 8 and self.start+len(x)==grids(seen), "Bad HERMES preview")
        features = x.flatten(0,1).unsqueeze(0)
        ids = torch.arange(self.start*CELLS,grids(seen)*CELLS,device=x.device)
        pos = positions(ids,self.prefix_len)
        out = m.language_model(inputs_embeds=features,past_key_values=m.kv_cache,
                               position_ids=pos,use_cache=True,return_dict=True)
        m.kv_cache = out.past_key_values
        for layer in range(m.num_layers):
            m._append_position_ids_layer_explicit(layer,pos[:,0,:])
        m.total_processed_frames = seen
        m.last_encoded_frames = len(x)*2
        self.start += count
        if seen%16:
            # Causal attention: removing the provisional last grid leaves all
            # earlier keys and values unchanged. Pruning builds new tensors.
            cache, loc = self.snapshot()
            if odd:
                cache = tuple((k[:,:,:-CELLS],v[:,:,:-CELLS]) for k,v in cache)
                loc = [p[:,:-CELLS] for p in loc]
            self.committed = cache,loc
        t = now()
        with redirect_stdout(io.StringIO()):
            m.predict_and_compress()
        self.view = self.snapshot()
        sizes = [k.shape[2]-self.prefix_len for k,v in self.view[0]]
        require(min(sizes)==max(sizes) and 0 < max(sizes)<=KV+1, "Unexpected HERMES layer lengths")
        self.sizes = sizes
        if seen%16==0:
            self.committed = self.view
        return now()-t

    def answer(self, suffix):
        m = self.m
        past, loc = self.view
        m._position_ids_cache = loc
        m._layer_position_ids.clear()
        starts = m._get_next_global_offset_per_layer()
        try:
            m._mrope_override = {i for i,start in enumerate(starts) if start!=starts[0]}
            for i,start in enumerate(starts):
                m._layer_position_ids[i] = m._build_position_ids_3d_for_text(start,suffix.shape[1],1)
            y = m.language_model(input_ids=suffix,past_key_values=as_cache(past),
                                 position_ids=m._layer_position_ids[0],use_cache=True,return_dict=True)
            return y.last_hidden_state[:,-1], dict(visual_tokens=self.sizes[0],
                                                 kv_min=min(self.sizes),kv_max=max(self.sizes))
        finally:
            m._layer_position_ids.clear()
            m._mrope_override.clear()


class Backend:
    def __init__(self, method, monitor):
        self.method, self.monitor = method,monitor
        self.m,self.processor,self.tokenizer = get_model(method)
        self.device = self.m.device
        self.cfg = self.m.config
        vc = self.cfg.vision_config
        require((vc.temporal_patch_size,vc.patch_size,vc.spatial_merge_size,vc.tokens_per_second)==(2,14,2,2)
                and self.m.language_model.config._attn_implementation=="sdpa", "Unexpected Qwen config")
        self.prefix, _ = self.split("test")
        self.check_positions()
        ids = [self.tokenizer.encode(s,add_special_tokens=False) for s in "ABCDE"]
        require(all(len(x)==1 for x in ids), "Non-atomic option labels")
        self.labels = [x[0] for x in ids]
        self.raw = None
        self.reverse = {}
        if method == "vaster":
            self.m.visual.merger.register_forward_pre_hook(self.capture)
        if method == "fluxmem":
            self.algo = upstream.load_class()(vision_start_token_id=self.cfg.vision_start_token_id,
                                             vision_end_token_id=self.cfg.vision_end_token_id,
                                             short_term_frames=8,mid_term_frames=64)
            require(self.algo.temporal_patch_size==2, "FluxMem needs paired Qwen grids")

    def split(self, text):
        chat = [{"role":"system","content":"You are a helpful assistant."},
                {"role":"user","content":[{"type":"video"},{"type":"text","text":text}]}]
        ids = self.tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)
        v = self.cfg.video_token_id
        require(ids.count(v)==1, "Expected one Qwen video placeholder")
        i = ids.index(v)
        require(ids[i-1]==self.cfg.vision_start_token_id and ids[i+1]==self.cfg.vision_end_token_id,
                "Qwen vision delimiters changed")
        return ids[:i],ids[i+1:]

    def check_positions(self):
        """Check temporal and image offsets against HF, including where time overtakes space."""
        prefix, suffix = self.split("check")
        start = len(prefix)
        for length in (1, 2, 8):
            ids = torch.tensor([prefix+[self.cfg.video_token_id]*(length*CELLS)+suffix])
            native, _ = self.m.model.get_rope_index(
                input_ids=ids,video_grid_thw=torch.tensor([[length,28,28]]),
                second_per_grid_ts=torch.tensor([2/0.5]))
            expected = torch.cat([text_positions(0,start,"cpu"),
                                  positions(torch.arange(length*CELLS),start),
                                  text_positions(suffix_start(2*length,start),len(suffix),"cpu")],dim=2)
            require(torch.equal(native,expected),"Native Qwen M-RoPE mismatch")

    def capture(self, module, args):
        self.raw = args[0]

    def release(self):
        self.state = self.stats = self.raw = self.orphan = None
        if self.method=="hermes":
            self.m.kv_cache = None
            self.m._position_ids_cache = []
            self.m._layer_position_ids.clear()
        torch.cuda.empty_cache()

    def reset(self, video):
        self.seen = self.encoded = self.forwards = 0
        self.kv_s = self.compression_s = 0.
        self.orphan = None
        self.stats = None
        if self.method=="hermes":
            self.state = Hermes(self.m,torch.tensor([self.prefix],device=self.device))
        elif self.method=="fluxmem":
            self.state = Flux(self.algo)
        else:
            self.state = Vaster(video)

    def write(self, frames):
        self.monitor.tick()
        pack,self.orphan = pair_batch(self.orphan,frames)
        self.seen += len(frames)
        odd = self.orphan is not None
        require(odd==bool(self.seen%2), "Pair phase drift")
        pack = [f.resize((SIZE,SIZE),Image.Resampling.BICUBIC) for f in pack]
        batch = self.processor(images=None,videos=[pack],do_resize=False,return_tensors="pt")
        grid = batch.video_grid_thw
        length = len(pack)//2
        require(grid.tolist()==[[length,28,28]], "Video processor changed paired grid")
        x = self.m.visual(batch.pixel_values_videos.to(self.device,self.m.dtype),
                          grid_thw=grid.to(self.device)).view(length,CELLS,-1)
        self.encoded += length
        t = now()
        if self.method=="hermes":
            self.compression_s += self.state.append(x,odd,self.seen)
        elif self.method=="fluxmem":
            self.state.append(x,odd)
        else:
            if length not in self.reverse:
                index,_ = self.m.visual.get_window_index(grid)
                self.reverse[length] = torch.argsort(index).to(self.device)
            # Pre-merger rows are in ViT window order, in groups of four.
            pooled = self.raw.reshape(length*CELLS,4,-1).float().mean(1)
            self.raw = None
            unit = torch.nn.functional.normalize(pooled[self.reverse[length]].view(length,CELLS,-1),dim=-1)
            self.state.append(x,unit,odd)
        self.kv_s += now()-t
        if self.method=="vaster":
            self.compression_s = self.kv_s

    def visual_answer(self, suffix):
        m = self.m
        n, start = grids(self.seen),len(self.prefix)
        before = torch.tensor([self.prefix],device=self.device)
        text = m.get_input_embeddings()(torch.cat([before,suffix],dim=1))
        memory_read_s = 0.
        if self.method=="vaster":
            hidden,index,stats = self.state.read(self.seen,self.device)
            pieces = [hidden]
        else:
            pieces = self.state.prefix()
            index = torch.arange(n*CELLS,device=self.device)
        hidden = torch.cat([text[0,:start],*pieces,text[0,start:]],dim=0).unsqueeze(0)
        pos = torch.cat([text_positions(0,start,self.device),positions(index,start),
                         text_positions(suffix_start(self.seen,start),suffix.shape[1],self.device)],dim=2)
        require(pos.shape[-1]==hidden.shape[1], "Invalid Qwen sequence layout")
        if self.method=="fluxmem":
            t = now()
            ids = torch.cat([before,torch.full((1,len(index)),self.cfg.video_token_id,device=self.device),
                             suffix],dim=1)
            grid = torch.tensor([[n,28,28]],device=self.device)
            hidden,pos,keep = self.state.read(m,ids,hidden,pos,grid)
            memory_read_s = now()-t
            selected = keep[(keep>=start)&(keep<start+len(index))]-start
            stats = dict(layout_sha256=layout_digest(selected.cpu().numpy()))
        count = hidden.shape[1]-text.shape[1]
        y = m.language_model(inputs_embeds=hidden,position_ids=pos,use_cache=False,return_dict=True)
        stats.update(visual_tokens=count,memory_read_s=memory_read_s)
        return y.last_hidden_state[:,-1],stats

    def answer(self, q):
        before, after = self.split(ovo.prompt(q))
        require(before==self.prefix, "Prompt prefix drift")
        suffix = torch.tensor([after],device=self.device)
        if self.method=="hermes":
            last,self.stats = self.state.answer(suffix)
        else:
            last,self.stats = self.visual_answer(suffix)
        logits = self.m.lm_head(last)[0,self.labels[:len(q["options"])]].float().tolist()
        self.forwards += 1
        text = len(before)+len(after)
        self.stats.update(text_tokens=text,input_tokens=text+self.stats["visual_tokens"],logits=logits,
                          forward=self.forwards,grids=grids(self.seen),grids_encoded=self.encoded,
                          odd_preview=self.orphan is not None)
        return study.choice(ovo.letters(q),logits)

    def read_stats(self):
        return self.stats
