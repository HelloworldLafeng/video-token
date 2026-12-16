"""One vision pass, separate histories for D/G, exactly three independent answer passes."""
from collections import deque

import torch

from design import ARMS, ovo, require, study
from cues import (CELLS, WINDOW, GradientHistory, boundaries, changes, frame_ids, gradients,
                  insertion_order, prune_times)
from adapters import now, pixels
from ours import Memory, VisualMemory
from readout import Recent3Readout, assemble


class TrackedMemory(Memory):
    """Count new selections before a completed window can leave the hash sample."""
    def __init__(self, video):
        super().__init__(video)
        self.committed = []

    def append(self, window):
        self.committed.append(window.positions)
        super().append(window)


class ThreeCues(Recent3Readout):
    def __init__(self, monitor):
        super().__init__()
        self.monitor = monitor
        self.lf = self.tokenizer.encode("\n", add_special_tokens=False)
        require(self.lf == [198], "Unexpected LF token")
        self.slot = 0

    def release(self):
        self.gradient = None
        super().release()

    def reset(self, video):
        super().reset(video)
        self.state.memory = TrackedMemory(video)
        self.gradient = VisualMemory(video, self.keep)
        self.gradient.memory = TrackedMemory(video)
        self.gradient.history = GradientHistory(video)
        self.pts, self.times = deque(), {}
        self.forward_count = self.changed = self.asked = 0
        self.pixel_s = self.gradient_s = 0.
        self.tag_cache = {}

    def write(self, frames):
        self.monitor.tick()
        for n in range(self.state.seen, self.state.seen + len(frames)):
            self.times[n] = self.pts.popleft()
        m = self.model
        x = pixels(m, frames).flatten(0, 1)
        raw = m.vision_tower(x, output_hidden_states=True).hidden_states[m.config.vision_feature_layer]
        projected = m.apply_pooling(m.multi_modal_projector(raw))
        t0 = now()
        unit = torch.nn.functional.normalize(m.apply_pooling(raw).float(), dim=-1)
        self.state.write(unit, projected)
        self.times = prune_times(self.state, self.times)
        t1 = now()
        self.gradient.history.push(gradients(frames))
        t2 = now()
        self.gradient.select(unit, projected)
        self.gradient.seen = self.state.seen
        # Recent-3 is independent of both histories and needs only one dense copy.
        self.gradient.recent = self.state.recent
        left, right = self.state.memory.committed, self.gradient.memory.committed
        require(len(left) == len(right), "Window count mismatch")
        self.changed += sum(changes(a, b) for a, b in zip(left, right))
        left.clear()
        right.clear()
        require(len(self.gradient.history.pending) == self.state.seen % WINDOW, "Gradient tail mismatch")
        t3 = now()
        self.pixel_s += t2 - t1
        self.gradient_s += t3 - t2
        self.kv_s += t3 - t0
        self.compression_s = self.kv_s

    def mark(self, visual, insertions):
        if not insertions:
            return visual, 0
        ids, order = insertion_order(len(visual), insertions)
        device = self.model.device
        extra = self.model.get_input_embeddings()(torch.tensor(ids, device=device))
        packed = torch.cat((visual, extra)).index_select(0, torch.tensor(order, device=device))
        return packed, len(ids)

    def timestamp(self, second):
        if second not in self.tag_cache:
            self.tag_cache[second] = self.tokenizer.encode(f"{second}s:", add_special_tokens=False)
        return self.tag_cache[second]

    def classify(self, text, split, visual, count):
        inputs = assemble(text, split, visual[None], self.model, include_newline=False)
        lm = self.model.language_model
        last = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        self.forward_count += 1
        return lm.lm_head(last)[0, self.labels[:count]].float().tolist()

    def answer(self, q):
        m = self.model
        labels = ovo.letters(q)
        require(2 <= len(labels) <= len(self.labels), "Bad option count")
        before, after = study.split_prompt(self.tokenizer, self.template, m.config.video_token_index,
                                           ovo.prompt(q), study.VARIANTS["D"]["system"])
        text = m.get_input_embeddings()(torch.tensor([before + after], device=m.device))
        visual, self.stats = self.state.read()
        gvisual, gstats = self.gradient.read()
        require(visual.shape == gvisual.shape, "G changed the visual token budget")
        ids = frame_ids(self.state)
        require(len(visual) == len(ids), "Visual layout mismatch")
        lf_starts, tags = boundaries(ids, self.state.seen, self.times)
        cutoff = max(0, self.state.seen - self.keep) * CELLS

        def sparse_positions(state):
            return [p for w in state.memory.read(state.partial) for p in w.positions if p < cutoff]

        altered = changes(sparse_positions(self.state), sparse_positions(self.gradient))
        self.stats.update(gradient_positions_sha256=gstats["base_positions_sha256"],
                          changed_visual=altered, nonempty_frames=len(lf_starts)+1,
                          timestamp_labels=[s for _, s in tags])
        common = visual.to(m.device)
        gvisual = gvisual.to(m.device)
        variants = {}
        order = tuple(ARMS)
        shift = (self.slot + self.asked) % len(order)
        for arm in order[shift:] + order[:shift]:
            start = now()
            if arm == "E":
                sequence, added = self.mark(common, [(i, self.lf) for i in lf_starts])
            elif arm == "F":
                sequence, added = self.mark(common, [(i, self.timestamp(s)) for i, s in tags])
            else:
                sequence, added = gvisual, 0
            logits = self.classify(text, len(before), sequence, len(labels))
            variants[arm] = dict(logits=logits, prediction=study.choice(labels, logits),
                                 added=added, inputs=len(sequence), read_s=now()-start)
            del sequence
        self.asked += 1
        self.stats["variants"] = variants
        # 007 replay needs one prediction column. It never feeds that answer into memory.
        return variants["E"]["prediction"]
