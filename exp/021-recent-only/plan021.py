"""Fixed 014 data and readout. Only access to earlier frames changes."""
import copy
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "018-anchor-endpoints"))
from plan018 import CODE14, REFERENCE_HASH
from plan014 import (DECODER, NFRAMES, NQUESTIONS, NVIDEOS, OURS, PREFIX, Run,
                     fingerprint, ovo, require, save, study as prompt)
from verify014 import require_full, verify

CELLS = 196
RECENT = (3, 2, 1)
LABELS = ("recent1", "recent2", "recent3", "full014")


def order_at(index, question):
    offset = (index + question) % len(RECENT)
    return RECENT[offset:] + RECENT[:offset]


def check_readout(a, q, keep, seen):
    n = min(keep, seen)
    tokens = n * CELLS
    require(n > 0 and a["recent_frames"] == keep and a["start_frame"] == seen-n
            and a["end_frame"] == seen and a["nonempty_frames"] == n
            and a["base_tokens"] == 0 and a["visual_tokens"] == a["extra_tokens"] == tokens
            and a["added"] == n-1 and a["inputs"] == tokens+n-1 < a["input_tokens"],
            f"Incorrect recent-{keep} layout for {q['id']}")
    require(a["prediction"] == prompt.choice(ovo.letters(q), a["logits"])
            and 0 < a["read_s"] < math.inf, f"Incorrect answer or time at {q['id']}")


class Study(Run):
    def __init__(self, code):
        self.base = Run(CODE14)
        ref = json.loads(self.base.target.read_text(encoding="utf8"))
        require(fingerprint(ref) == REFERENCE_HASH and ref["config"] == self.base.config
                and ref["questions"] == NQUESTIONS and ref["videos"] == NVIDEOS,
                "Unexpected 014 report or protocol")
        self.reference = ref["table"][OURS]
        self.expected_check = ref["verification"]
        self.name = f"ovo-rt-bt-full-fps0.5-recent-only-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "021" / self.name
        self.target = HERE / "results" / (self.name + ".json")
        self.videos, self.items = self.base.videos, self.base.items
        self.panel, self.expected = self.base.panel, self.base.expected
        params = self.base.config["methods"][OURS]
        require((params["window"], params["anchors"], params["budget"], params["recent_frames"],
                 params["cells"], params["max_windows"], params["lf_id"]) == (4,32,64,3,CELLS,64,198),
                "Expected the 014 32+32, Recent-3 E reference")
        self.config = dict(experiment="021", code=code, reference_code=CODE14,
                           reference_file=self.base.target.name, reference_sha256=REFERENCE_HASH,
                           reference_params=params, budget=0, recent_frames=list(RECENT),
                           readout={k: params[k] for k in ("arm", "lf_id", "system", "image_newline", "cells")},
                           primary="full014 minus recent3", order="rotate by video and question index",
                           timing="shared replay, synchronized independent readouts",
                           **{k: self.base.config[k] for k in (
                               "model", "model_revision", "dataset_revision", "annotation_revision",
                               "annotation_sha256", "precision", "fps", "decoder", "chunk", "seed",
                               "videos", "panel_indices", "torch", "transformers")})
        self.identity = fingerprint(self.config)

    def initialize(self, create=False):
        # Reuse the server checks if possible. On a fresh clone rebuild only CPU checks
        # in 021, keeping 014's identity so its content digest can be compared directly.
        inputs = copy.copy(self.base)
        try:
            checked = require_full(inputs)
            source = "014"
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            inputs.root = self.root / "inputs"
            if create:
                print("Rechecking AUTO-8 inputs under 021. No 014 inference.", flush=True)
                verify(inputs)
            checked = require_full(inputs)
            source = "021"
        require(all(checked[k] == self.expected_check[k] for k in ("digest", "videos", "frames", "questions"))
                and checked["frames"] == NFRAMES, "Input content differs from 014")
        self.verification = dict(checked, source=source)
        self.base.verified = inputs.verified
        self.verified = inputs.verified
        super().initialize(create=create)

    def validate(self, method, i, row):
        require(method == row["method"] == OURS and row["run"] == self.identity
                and row["video"] == self.videos[i] and row["arm"] == "E", f"Wrong checkpoint {i}")
        qa = row["questions"]
        ref = self.verified[i]
        require(row["input_digest"] == ref["digest"] and row["decoder"] == DECODER
                and row["frames"] == self.expected[i] == qa[-1]["frames"]
                and [{k:q[k] for k in PREFIX} for q in qa] == ref["prefixes"]
                and row["single_readouts"] == len(RECENT)*len(qa), f"Bad prefix or answer count {i}")
        old = None
        if self.base.path(OURS, i).is_file():
            old = self.base.read(OURS, i)["questions"]
        for j, (q, gt) in enumerate(zip(qa, self.items[self.videos[i]], strict=True)):
            reads = q["readouts"]
            require(all(q[k] == gt[k] for k in ("id", "time", "task", "answer"))
                    and 0 <= q["last_pts"] <= q["time"] and q["prediction"] == reads["3"]["prediction"]
                    and q["order"] == list(order_at(i, j)) and set(reads) == {"1", "2", "3"},
                    f"Wrong question, order or arm at {q['id']}")
            for keep in RECENT:
                check_readout(reads[str(keep)], gt, keep, q["frames"])
            prompt_len = reads["3"]["input_tokens"] - reads["3"]["inputs"]
            require(all(a["input_tokens"] - a["inputs"] == prompt_len for a in reads.values())
                    and 0 <= q["flush_s"] <= q["response_s"] < math.inf
                    and sum(a["read_s"] for a in reads.values()) <= q["response_s"] - q["flush_s"] + 1e-5,
                    f"Bad prompt length or timing at {q['id']}")
            if old is not None:
                orig = old[j]
                require(all(q[k] == orig[k] for k in PREFIX)
                        and orig["prediction"] == self.reference["predictions_by_id"][q["id"]]
                        and orig["input_tokens"] - orig["inputs"] == prompt_len
                        and orig["visual_tokens"] >= reads["3"]["visual_tokens"],
                        f"Mismatch against 014 at {q['id']}")
        read_s = sum(q["response_s"] - q["flush_s"] for q in qa)
        require(0 < row["write_s"] and 0 <= row["decode_s"]
                and row["write_s"] + row["decode_s"] + read_s <= row["wall_s"] + 1e-5 < math.inf
                and row["gpu"] and row["gpu_class"] in ("idle","shared")
                and row["reserved_panel"] == (i in self.panel)
                and row["peak_reserved_bytes"] >= row["peak_bytes"] > 0, f"Invalid shared timing {i}")
        return row
