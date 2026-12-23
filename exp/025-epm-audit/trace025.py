"""Observe untouched 024 writes and compare two native representations on identical prefixes."""
import torch
from PIL import Image

from plan025 import require, study, ovo
from oracle025 import window_permutation, from_features
import backend024 as b24
from memory024 import layout_digest


class Trace:
    def __init__(self, base, chunk=2048):
        self.base = base
        self.device = base.device
        self.chunk = chunk
        base.m.visual.register_forward_pre_hook(self.capture_pixels)
        base.m.visual.merger.register_forward_hook(self.capture_merger)

    def capture_pixels(self, module, args):
        self.pixels = args[0]

    def capture_merger(self, module, args, output):
        self.raw,self.projected = args[0],output

    def restore(self, length):
        # Scatter the PRE- and POST-merger rows independently, never using the 024 inverse.
        order = torch.tensor(window_permutation(length),device=self.device)
        unit = torch.empty((length*196,self.raw.shape[-1]),device=self.device,dtype=torch.float32)
        unit[order] = self.raw.reshape(length*196,4,-1).float().mean(dim=1)
        x = torch.empty_like(self.projected)
        x[order] = self.projected
        self.raw = self.projected = None
        return x.view(length,196,-1),torch.nn.functional.normalize(unit.view(length,196,-1),dim=-1)

    def release(self):
        if self.base.state is not None and "append" in vars(self.base.state):
            del self.base.state.append
        self.pixels = self.raw = self.projected = self.unpaired = None
        self.pair = self.single = self.temp = self.stats = None
        self.base.release()

    def reset(self, video):
        self.video = video
        self.base.reset(video)
        self.pair,self.single = [],[]
        self.unpaired = self.temp = None
        self.pix_ok = self.order_ok = True
        self.kv_s = self.compression_s = 0.
        # Audit the exact selected input, including cached reverse permutation.
        original = self.base.state.append
        def observe(x,u,odd):
            expected,unit = self.restore(len(x))
            self.order_ok &= torch.equal(expected,x) and torch.equal(unit,u)
            for j in range(len(x)-int(odd)):
                self.pair.append((expected[j],unit[j]))
            self.temp = (expected[-1],unit[-1]) if odd else None
            original(x,u,odd)
        self.base.state.append = observe

    def write(self,frames):
        b = self.base
        b.write(frames)
        # Single-image input independently patchifies the same real samples.
        # A Qwen image internally duplicates itself, and consumes one time slot.
        packed = self.pixels.view(-1,784,3,2,14,14)
        del self.pixels
        for offset in range(0,len(frames),8):
            images = [f.resize((392,392),Image.Resampling.BICUBIC) for f in frames[offset:offset+8]]
            batch = b.processor(images=images,do_resize=False,return_tensors="pt")
            require(batch.image_grid_thw.tolist()==[[1,28,28]]*len(images),"Bad image layout")
            x = b.m.visual(batch.pixel_values.to(self.device,b.m.dtype),grid_thw=batch.image_grid_thw.to(self.device))
            # Here each image has its own grid, identical spatial window traversal.
            grid,unit = self.restore(len(images))
            require(torch.equal(grid,x.view(len(images),196,-1)), "Unexpected single-frame raster order")
            self.single.extend(zip(grid.unbind(),unit.unbind()))
            single = self.pixels.view(-1,784,3,2,14,14)
            self.pix_ok &= torch.equal(single[:,:,:,0],single[:,:,:,1])
            pixels = single[:,:,:,0]
            if offset==0:
                parts = [] if self.unpaired is None else [self.unpaired]
            parts.append(pixels)
        joined = torch.cat(parts)
        self.unpaired = joined[-1:].clone() if len(joined)%2 else None
        if self.unpaired is not None:
            joined = torch.cat([joined,self.unpaired])
        self.pix_ok &= torch.equal(joined[::2],packed[:,:,:,0]) and torch.equal(joined[1::2],packed[:,:,:,1])
        self.pixels = None
        require(len(self.single)==b.seen and len(self.pair)==b.seen//2
                and (self.temp is not None)==bool(b.seen%2),"Temporal phase error")

    def positions(self, pre, post, length, width):
        # Use the real model's full, unpruned positions before gathering any rows.
        ids = torch.tensor([pre+[self.base.cfg.video_token_id]*(length*196)+post])
        pos,_ = self.base.m.model.get_rope_index(input_ids=ids,
                  video_grid_thw=torch.tensor([[length,28,28]]),
                  second_per_grid_ts=torch.tensor([2.0*width]))
        return pos.to(self.device)

    def infer(self, q, text, pre, features, pos, index=None):
        b = self.base
        s = len(pre)
        flat = features.flatten(0,1)
        n = len(flat)
        if index is not None:
            ind = torch.tensor(index,device=self.device)
            flat = flat[ind]
            pos = torch.cat([pos[:,:,:s],pos[:,:,s+ind],pos[:,:,s+n:]],dim=2)
        inputs = torch.cat([text[0,:s],flat,text[0,s:]])[None]
        require(pos.shape[-1]==inputs.shape[1]<=b.m.language_model.config.max_position_embeddings,
                "Wrong sequence length or Qwen context exceeded")
        # Bound transient language activations on long dense prefixes. Cache never crosses a question.
        chunk = self.chunk if index is None else inputs.shape[1]
        cache = None
        for i in range(0,inputs.shape[1],chunk):
            out = b.m.language_model(inputs_embeds=inputs[:,i:i+chunk],position_ids=pos[:,:,i:i+chunk],
                                     past_key_values=cache,use_cache=inputs.shape[1]>chunk,return_dict=True)
            cache = out.past_key_values
        logits = b.m.lm_head(out.last_hidden_state[:,-1])[0,b.labels[:len(q["options"])]].float().tolist()
        a = dict(prediction=study.choice(ovo.letters(q),logits),logits=logits,visual=len(flat))
        if index is not None:
            a["layout"] = layout_digest(index)
        return a

    def answer(self,q):
        b = self.base
        pred = b.answer(q)
        snap = b.read_stats()
        views = dict(pair_vaster=dict(prediction=pred,logits=snap["logits"],visual=snap["visual_tokens"],
                                      layout=snap["layout_sha256"]))
        pre,post = b.split(ovo.prompt(q))
        text = b.m.get_input_embeddings()(torch.tensor([pre+post],device=self.device))
        checks = dict(pair_pixels=self.pix_ok,feature_order=self.order_ok)
        for mode, width, seq in (("pair",2,self.pair+([self.temp] if self.temp is not None else [])),
                                 ("single",1,self.single)):
            feat = torch.stack([s[0] for s in seq])
            unit = torch.stack([s[1] for s in seq])
            indices = from_features(self.video,unit,b.seen,width)
            pos = self.positions(pre,post,len(seq),width)
            if mode=="pair":
                hidden,idx,_ = b.state.read(b.seen,self.device)
                actual = idx.tolist()
                require(actual==sorted(set(actual)) and actual[-1]<len(seq)*196 and actual[0]>=0,
                        "Invalid absolute indices")
                difference = len(set(indices).symmetric_difference(actual))
                checks["selector"] = indices==actual
                gathered = feat.flatten(0,1)[idx]
                checks["vector_gather"] = torch.equal(hidden,gathered)
                max_error = (hidden-gathered).abs().max().item()
                start = len(pre)
                checks["mrope"] = (torch.equal(pos[:,:,idx+start],b24.positions(idx,start)) and
                  torch.equal(pos[:,:,:start],b24.text_positions(0,start,self.device)) and
                  torch.equal(pos[:,:,-len(post):],b24.text_positions(
                      b24.suffix_start(b.seen,start),len(post),self.device)))
            else:
                views["single_vaster"] = self.infer(q,text,pre,feat,pos,indices)
            views[mode+"_dense"] = self.infer(q,text,pre,feat,pos)
        self.stats = dict(arms=views,checks=checks,vector_max_error=max_error,
                          selector_symmetric_difference=difference,text_tokens=snap["text_tokens"])
        return pred

    def read_stats(self):
        return self.stats
