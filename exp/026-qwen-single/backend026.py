"""Only the 025 independent-image path, with online selection rather than full-prefix storage."""
from PIL import Image
import torch

from plan026 import CELLS, MICRO_BATCH, SIZE, ovo, require, study
from memory026 import SingleMemory, spatial_time, suffix_start
from backend024 import Backend, now, text_positions


def positions(index,start):
    return torch.stack(spatial_time(index,start))[:,None,:]


class SingleBackend(Backend):
    def __init__(self,monitor):
        # Load the common Qwen backbone and pre-merger hook, no auxiliary memory models.
        super().__init__("vaster",monitor)

    def check_positions(self):
        before,after = self.split("check")
        start = len(before)
        for n in (1,2,5,16):
            ids = torch.tensor([before+[self.cfg.video_token_id]*(n*CELLS)+after])
            reference,_ = self.m.model.get_rope_index(
                input_ids=ids,video_grid_thw=torch.tensor([[n,28,28]]),
                second_per_grid_ts=torch.tensor([2.0]))
            actual = torch.cat([text_positions(0,start,"cpu"),
                                positions(torch.arange(n*CELLS),start),
                                text_positions(suffix_start(n,start),len(after),"cpu")],dim=2)
            require(torch.equal(actual,reference),"025 M-RoPE mismatch")

    def reset(self,video):
        self.seen = self.encoded = self.forwards = 0
        self.kv_s = self.compression_s = 0.
        self.stats = None
        self.state = SingleMemory(video)

    def write(self,frames):
        self.monitor.tick()
        require(0<len(frames)<=16,"Unexpected OVO flush")
        for off in range(0,len(frames),MICRO_BATCH):
            # Same PIL and image processor call boundaries as trace025.Trace.write.
            images = [f.resize((SIZE,SIZE),Image.Resampling.BICUBIC) for f in frames[off:off+MICRO_BATCH]]
            n = len(images)
            batch = self.processor(images=images,do_resize=False,return_tensors="pt")
            grid = batch.image_grid_thw
            require(grid.tolist()==[[1,28,28]]*n,"Expected independent Qwen images")
            x = self.m.visual(batch.pixel_values.to(self.device,self.m.dtype),
                              grid_thw=grid.to(self.device)).view(n,CELLS,-1)
            self.encoded += len(x)
            t = now()
            if n not in self.reverse:
                order,_ = self.m.visual.get_window_index(grid)
                self.reverse[n] = torch.argsort(order).to(self.device)
            pooled = self.raw.reshape(n*CELLS,4,-1).float().mean(1)
            self.raw = None
            unit = torch.nn.functional.normalize(pooled[self.reverse[n]].view(n,CELLS,-1),dim=-1)
            self.state.append(unit,x,final=off+n==len(frames))
            self.kv_s += now()-t
            self.seen += n
            del batch,x,unit,pooled
        self.compression_s = self.kv_s
        require(self.seen==self.state.seen==self.encoded,"Lost or repeated samples")

    def answer(self,q):
        pre,post = self.split(ovo.prompt(q))
        require(pre==self.prefix,"Prompt drift")
        start = len(pre)
        text = self.m.get_input_embeddings()(torch.tensor([pre+post],device=self.device))
        hidden,index,stats = self.state.read(self.device)
        inputs = torch.cat([text[0,:start],hidden,text[0,start:]])[None]
        pos = torch.cat([text_positions(0,start,self.device),positions(index,start),
                         text_positions(suffix_start(self.seen,start),len(post),self.device)],dim=2)
        require(inputs.shape[1]==pos.shape[-1],"Wrong M-RoPE length")
        out = self.m.language_model(inputs_embeds=inputs,position_ids=pos,use_cache=False,return_dict=True)
        logits = self.m.lm_head(out.last_hidden_state[:,-1])[0,self.labels[:len(q["options"])]].float().tolist()
        self.forwards += 1
        self.stats = dict(stats,logits=logits,text_tokens=len(pre)+len(post),input_tokens=inputs.shape[1],
                          visual_tokens=len(index),forward=self.forwards,grids=self.seen,grids_encoded=self.encoded)
        return study.choice(ovo.letters(q),logits)
