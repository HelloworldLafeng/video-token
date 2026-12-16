"""Only the FluxMem port is executable. All prior methods are read-only."""
import json
import math
import sys

from upstream import HERE, SPEC, CELLS, SHORT, MID, THRESHOLD

EXP9 = HERE.parent / "009-d-timing"
sys.path.insert(1, str(EXP9))
from timing_run import TimingRun, ovo, require, save, study

RESULT9 = EXP9 / "results" / "ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json"
RESULT10 = HERE.parent / "010-temporal-cues/results/ovo-rt-bt-full-fps0.5-EFG-b80a4034b8.json"
METHOD = "fluxmem"
LABEL = "FluxMem (OneVision port)"
CONFIG = dict(cells=CELLS, short_frames=SHORT, medium_frames=MID, temporal_patch_size=1,
              direct_drop_sim_threshold=THRESHOLD, pair_distance_threshold=None,
              input="OneVision projected pooled embeddings", window="full causal prefix",
              lm_positions="contiguous OneVision", system=study.SYSTEM, image_newline=False)


class FluxRun(ovo.Run):
    def __init__(self, code, limit=None):
        super().__init__(code, 0.5, limit)
        self.reference = json.loads(RESULT9.read_text(encoding="utf8"))
        self.prior = TimingRun(self.reference["config"]["code"])
        require(self.reference["config"] == self.prior.config and self.videos == self.prior.videos[:limit],
                "009 protocol changed")
        self.panel = self.prior.panel.intersection(range(len(self.videos)))
        self.name = f"ovo-rt-bt-{self.config['scope']}-fps0.5-fluxmem-ov-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "011" / self.name
        self.target = HERE / "results" / (self.name + ".json") if self.full else self.root / "smoke.json"
        self.config.update(experiment="011", methods={METHOD: CONFIG}, upstream={METHOD: SPEC},
                           label=LABEL, references=[RESULT9.name, RESULT10.name], batch_size=1,
                           panel_indices=sorted(self.panel), clock="007 replay, 009 split, CUDA sync")
        self.identity = ovo.digest(json.dumps(self.config, sort_keys=True).encode())

    def file(self, i):
        return self.path(METHOD, i)

    def missing(self):
        return [i for i in range(len(self.videos)) if not self.file(i).is_file()]

    def validate(self, method, i, row):
        super().validate(method, i, row)
        require(method == METHOD and row["single_readouts"] == len(row["questions"]),
                "Expected one FluxMem answer per question")
        for a, q in zip(row["questions"], self.items[self.videos[i]]):
            n = a["frames"]
            counts = [a[k] for k in ("short_tokens", "mid_tokens", "long_tokens")]
            require(a["prediction"] == study.choice(ovo.letters(q), a["logits"])
                    and all(isinstance(k, int) and k >= 0 for k in counts)
                    and counts[0] == min(n, SHORT)*CELLS
                    and counts[1] <= min(max(0, n-SHORT), MID)*CELLS
                    and counts[2] <= max(0, n-SHORT-MID)*CELLS
                    and sum(counts) == a["visual_tokens"] < a["input_tokens"],
                    f"Invalid FluxMem result at {q['id']}")
        read = sum(q["response_s"]-q["flush_s"] for q in row["questions"])
        require(0 <= row["decode_s"] and row["compression_s"] == row["kv_s"]
                and row["decode_s"] + row["write_s"] + read <= row["wall_s"] + 1e-5
                and row["peak_reserved_bytes"] >= row["peak_bytes"]
                and row["gpu_class"] in ("idle", "shared") and math.isfinite(row["min_free_mib"]),
                "Inconsistent timing or GPU statistics")
        return row
