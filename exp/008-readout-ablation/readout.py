"""One Recent-3 visual stream per video, one shared memory read per question."""
import torch
import transformers

from study import BASE_METHOD, VARIANTS, choice, ovo, require, split_prompt
from ours import Ours


def assemble(text, split, visual, model, include_newline):
    pieces = [text[:, :split], visual]
    if include_newline:
        pieces.append(model.image_newline.view(1, 1, -1))
    pieces.append(text[:, split:])
    return torch.cat(pieces, dim=1)


class Recent3Readout(Ours):
    def __init__(self):
        require(torch.__version__.split("+")[0] == "2.4.1" and transformers.__version__ == "4.46.3",
                "Activate the pinned video-token environment")
        super().__init__(BASE_METHOD)

    def answer(self, q):
        m = self.model
        labels = ovo.letters(q)
        require(2 <= len(labels) <= len(self.labels), "Unexpected option count")
        text = ovo.prompt(q)
        hidden_visual, self.stats = self.state.read()
        visual = hidden_visual[None].to(m.device)
        reads = {}
        suffix = None
        for arm, config in VARIANTS.items():
            before, after = split_prompt(self.tokenizer, self.template, m.config.video_token_index,
                                         text, config["system"])
            require(suffix is None or suffix == after, "Question tokens changed between readouts")
            suffix = after
            ids = torch.tensor([before + after], device=m.device)
            embeddings = m.get_input_embeddings()(ids)
            inputs = assemble(embeddings, len(before), visual, m, config["image_newline"])
            lm = m.language_model
            last = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
            logits = lm.lm_head(last)[0, self.labels[:len(labels)]].float().tolist()
            reads[arm] = dict(prediction=choice(labels, logits), logits=logits)
        self.stats["readouts"] = reads
        # replay() has a single prediction column; D is also in readouts.
        return reads["D"]["prediction"]
