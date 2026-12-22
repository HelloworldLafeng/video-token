"""One B=16 sparse-only replay, paired with the published 019 Recent-3 arm."""
import copy
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "019-visual-budget"))
import plan019
from plan019 import (DECODER, MAX_WINDOWS, NFRAMES, NQUESTIONS, NVIDEOS, OURS, PREFIX, WINDOW,
                     fingerprint, ovo, require, save, study)
from verify014 import require_full, verify

CODE19 = "91c03aaee60b551bea94706779c1077a545d4ef3"
HASH19 = "8cd8d6e0a2b952c15358c56ee51de1a5fe1aa3d565874574c19b76edb853cfe7"
BUDGET = 16


def check_sparse(q):
    n = q["frames"]
    windows = min(MAX_WINDOWS, (n + WINDOW - 1)//WINDOW)
    count = q["nonempty_frames"]
    # Each nonempty window contributes 16 distinct positions, but not necessarily
    # one from every frame. Only retained frames receive separators.
    require(n > 0 and q["base_tokens"] == q["visual_tokens"] == windows * BUDGET
            and q["extra_tokens"] == 0 and len(q["base_positions_sha256"]) == 64
            and windows <= count <= min(n, windows * WINDOW)
            and q["added"] == count - 1
            and q["inputs"] == q["visual_tokens"] + q["added"] < q["input_tokens"],
            f"Bad sparse-only readout at {q['id']}")


class SparseRun(plan019.BudgetArm):
    # 019's verifier assumes three dense frames. Keep its input and timing checks
    # and validate the sparse sequence instead.
    def validate(self, method, i, row):
        require(method == OURS and row["method"] == method and row["arm"] == "E"
                and row["run"] == self.identity and row["video"] == self.videos[i],
                f"Wrong budget, video or readout at video {i}")
        ref = self.verified[i]
        qa = row["questions"]
        require(row["input_digest"] == ref["digest"] and row["decoder"] == DECODER
                and row["frames"] == self.expected[i] == qa[-1]["frames"]
                and [{k:q[k] for k in PREFIX} for q in qa] == ref["prefixes"]
                and row["single_readouts"] == len(qa), f"Wrong input or pass count at video {i}")
        for q, original in zip(qa, self.items[self.videos[i]], strict=True):
            check_sparse(q)
            require(all(q[k] == original[k] for k in ("id", "time", "answer", "task"))
                    and q["prediction"] == study.choice(ovo.letters(original), q["logits"])
                    and 0 <= q["last_pts"] <= q["time"] and 0 <= q["flush_s"] <= q["response_s"] < math.inf,
                    f"Wrong question or response at {q['id']}")
        read_s = sum(q["response_s"] - q["flush_s"] for q in qa)
        require(0 < row["compression_s"] == row["kv_s"] <= row["write_s"]
                and 0 <= row["decode_s"] and 0 < read_s
                and row["decode_s"] + row["write_s"] + read_s <= row["wall_s"] + 1e-5 < math.inf
                and row["gpu"] and row["gpu_class"] in ("idle", "shared") and math.isfinite(row["min_free_mib"])
                and row["reserved_panel"] == (i in self.panel) and row["peak_reserved_bytes"] >= row["peak_bytes"] > 0,
                "Invalid stage timings or GPU accounting")
        return row


class Study:
    def __init__(self, code):
        old = plan019.Study(CODE19)
        result = json.loads(old.target.read_text(encoding="utf8"))
        require(fingerprint(result) == HASH19 and result["config"] == old.config
                and result["questions"] == NQUESTIONS and result["videos"] == NVIDEOS
                and result["verification"]["digest"] == old.expected_check["digest"],
                "019 reference or dataset changed")
        self.base = old.base
        self.previous = old.arms[BUDGET]
        self.old_inputs = old.root / "inputs"
        self.expected_check = old.expected_check
        self.reference = result["arms"][str(BUDGET)]
        require(self.reference["anchors"] == self.reference["sweep"] == 8
                and old.config["common"]["recent_frames"] == 3, "Expected 019 8+8, Recent-3")
        self.name = f"ovo-rt-bt-full-fps0.5-b16-recent0-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "020" / self.name
        self.target = HERE / "results" / (self.name + ".json")
        self.config = {k:v for k,v in old.config.items()
                       if k not in ("budgets", "measured_budgets", "baseline")}
        self.config.update(experiment="020", code=code, reference_code=CODE19, reference_sha256=HASH19,
                           reference_file=old.target.name, budget=BUDGET, anchors=8, sweep=8,
                           common=dict(old.config["common"], recent_frames=0),
                           baseline_recent_frames=3, measured_recent_frames=[0])
        self.run = SparseRun(self, BUDGET)

    def initialize(self, create=False):
        inputs = copy.copy(self.base)
        for source, root in (("014", self.base.root), ("019", self.old_inputs), ("020", self.root/"inputs")):
            inputs.root = root
            try:
                checked = require_full(inputs)
                break
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                if source == "020":
                    if not create:
                        raise
                    checked = verify(inputs)
        require(all(checked[k] == self.expected_check[k] for k in ("digest", "videos", "frames", "questions"))
                and checked["frames"] == NFRAMES, "Input content differs from 019")
        self.verification = dict(checked, source=source)
        self.previous.verified = self.run.verified = inputs.verified
        self.run.initialize(create=create)

    def check_row(self, i, row):
        require(row["budget"] == BUDGET and row["recent_frames"] == 0, "Wrong 020 treatment")
        counts = row["counts_by_frame"]
        full = row["frames"] // WINDOW
        previews = {q["frames"] for q in row["questions"] if q["frames"] % WINDOW}
        require(len(counts) == 2 and all(len(c) == WINDOW and min(c) >= 0
                                        and sum(c) == full * (BUDGET//2) for c in counts)
                and row["selection_calls"] == full + len(previews), "Invalid split or preview count")
        if self.previous.path(OURS, i).is_file():
            old = self.previous.read(OURS, i)
            for q, orig in zip(row["questions"], old["questions"], strict=True):
                require(all(q[k] == orig[k] for k in (*PREFIX, "base_tokens", "base_positions_sha256"))
                        and orig["prediction"] == self.reference["predictions_by_id"][q["id"]]
                        and q["input_tokens"] - q["inputs"] == orig["input_tokens"] - orig["inputs"],
                        f"019 sparse history, prediction or prompt mismatch at {q['id']}")
        return row

    def read(self, i):
        return self.check_row(i, self.run.read(OURS, i))
