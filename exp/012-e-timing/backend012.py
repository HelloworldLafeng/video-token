"""One 009 visual memory. Locate and insert 010 E's LF inside the timed answer."""
import numpy as np
import torch

from plan012 import LF_ID, ovo, require, study
from cues import frame_ids, insertion_order
from readout import Recent3Readout, assemble


class TimedE(Recent3Readout):
    def __init__(self, monitor):
        super().__init__()
        self.monitor = monitor
        self.lf = self.tokenizer.encode("\n", add_special_tokens=False)
        require(self.lf == [LF_ID], "Unexpected LF token")

    def reset(self, video):
        super().reset(video)
        self.forwards = 0

    def write(self, frames):
        self.monitor.tick()
        super().write(frames)

    def answer(self, q):
        model = self.model
        labels = ovo.letters(q)
        require(2 <= len(labels) <= len(self.labels), "Unexpected option count")
        text = ovo.prompt(q)
        hidden, self.stats = self.state.read()
        visual = hidden.to(model.device)
        before, after = study.split_prompt(self.tokenizer, self.template, model.config.video_token_index,
                                           text, study.VARIANTS["D"]["system"])
        ids = torch.tensor([before + after], device=model.device)
        embed = model.get_input_embeddings()
        embeddings = embed(ids)

        # Same frame map and gather order as 010. No F timestamps or second G history.
        frames = frame_ids(self.state)
        require(len(visual) == len(frames) and frames[-1] == self.state.seen - 1, "Bad frame layout")
        starts = (np.flatnonzero(frames[1:] != frames[:-1]) + 1).tolist()
        if starts:
            extra, order = insertion_order(len(visual), [(i, self.lf) for i in starts])
            marks = embed(torch.tensor(extra, device=model.device))
            visual = torch.cat((visual, marks)).index_select(0, torch.tensor(order, device=model.device))
        inputs = assemble(embeddings, len(before), visual[None], model, include_newline=False)
        lm = model.language_model
        last = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        self.forwards += 1
        logits = lm.lm_head(last)[0, self.labels[:len(labels)]].float().tolist()
        self.stats.update(logits=logits, nonempty_frames=len(starts)+1, added=len(starts),
                          inputs=len(visual), input_tokens=inputs.shape[1])
        return study.choice(labels, logits)
