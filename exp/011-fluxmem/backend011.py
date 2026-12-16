"""Single-policy FluxMem on the same frozen LLaVA-OneVision and option readout as 009."""
import json
import torch
import transformers

from plan011 import CONFIG, ovo, require, study
from adapters import Backend, now, pixels
from memory011 import StreamMemory
from upstream import load_class


class FluxBackend(Backend):
    def __init__(self, monitor):
        require(torch.__version__.split("+")[0] == "2.4.1" and transformers.__version__ == "4.46.3",
                "Activate the locked video-token environment")
        self.monitor = monitor
        self.cls = load_class()
        model = transformers.LlavaOnevisionForConditionalGeneration.from_pretrained(
            str(ovo.MODEL), local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=True,
            attn_implementation="sdpa").to("cuda").requires_grad_(False)
        model.processor = transformers.LlavaOnevisionProcessor.from_pretrained(
            str(ovo.MODEL), local_files_only=True)
        super().__init__(model)
        self.template = json.loads((ovo.MODEL / "chat_template.json").read_text(encoding="utf8"))["chat_template"]

    def release(self):
        self.state = self.stats = None
        torch.cuda.empty_cache()

    def reset(self, video):
        self.state = StreamMemory(self.cls)
        self.stats = None
        self.forwards = 0
        self.kv_s = self.compression_s = 0.

    def write(self, frames):
        self.monitor.tick()
        m = self.model
        x = pixels(m, frames).flatten(0, 1)
        raw = m.vision_tower(x, output_hidden_states=True).hidden_states[m.config.vision_feature_layer]
        projected = m.apply_pooling(m.multi_modal_projector(raw))
        start = now()
        self.state.append(projected)
        self.kv_s += now() - start
        self.compression_s = self.kv_s

    def answer(self, q):
        m = self.model
        labels = ovo.letters(q)
        require(2 <= len(labels) <= len(self.labels), "Invalid option count")
        visual, self.stats = self.state.read()
        before, after = study.split_prompt(self.tokenizer, self.template, m.config.video_token_index,
                                           ovo.prompt(q), CONFIG["system"])
        text = m.get_input_embeddings()(torch.tensor([before + after], device=m.device))
        inputs = torch.cat((text[:, :len(before)], visual[None], text[:, len(before):]), dim=1)
        lm = m.language_model
        last = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        logits = lm.lm_head(last)[0, self.labels[:len(labels)]].float().tolist()
        self.stats.update(logits=logits, input_tokens=inputs.shape[1])
        self.forwards += 1
        return study.choice(labels, logits)

    def read_stats(self):
        return self.stats
