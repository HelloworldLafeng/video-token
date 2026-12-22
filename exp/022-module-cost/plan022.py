"""OVO's original 014 timeline, with one paired module benchmark per complete window."""
import copy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "018-anchor-endpoints"))
from plan018 import CODE14, REFERENCE_HASH
from plan014 import NFRAMES, NQUESTIONS, NVIDEOS, OURS, PREFIX, Run, fingerprint, ovo, require, save
from verify014 import require_full, verify
from policies import ANCHORS, BLOCK, BUDGET, CELLS, WINDOW

SCORERS = ("anchor", "keydiff")
FILLERS = ("sweep", "random", "same", "local")
METHODS = SCORERS + FILLERS
COLUMNS = ("score_or_copy_ns", "select_ns", "gpu_peak_delta_bytes", "to_host_bytes")
METHOD = "modules"


def validate_profile(data, frames, prefixes):
    n = frames // WINDOW
    previews = sorted({q["frames"] for q in prefixes if q["frames"] % WINDOW})
    require(data["windows"] == n and data["previews"] == previews, "Window/preview count mismatch")
    require(set(data["measurements"]) == set(METHODS) and set(data["coverage"]) == set(FILLERS),
            "Wrong method set")
    dim = data["dim"]
    require(dim > 0, "Invalid visual dimension")
    for key, rows in data["measurements"].items():
        require(len(rows) == n, f"Missing {key} timings")
        copy_bytes = (WINDOW*CELLS*4 if key in SCORERS else
                      WINDOW*CELLS*dim*4 if key in ("same", "local") else 0)
        for prep, core, peak, transfer in rows:
            require(core > 0 and peak >= 0 and transfer == copy_bytes
                    and (prep > 0 if transfer else prep == 0), f"Invalid {key} measurement")
    for key, blocks in data["coverage"].items():
        require(len(blocks) == frames//BLOCK and all(0 < x <= (BLOCK//WINDOW)*ANCHORS for x in blocks),
                f"Bad {key} coverage")
    state = data["state_bytes"]
    require(set(state) == set(METHODS) and all(min(x.values()) >= 0 for x in state.values())
            and state["sweep"]["cpu"] == CELLS*8 and state["random"]["cpu"] == 0
            and state["anchor"]["gpu"] == (CELLS * dim * 4 if n else 0)
            and all(state[k]["cpu"] == CELLS*dim*4 + CELLS+1 for k in ("same", "local"))
            and state["keydiff"]["fixed_prefix_gpu"] > 0, "Unexpected persistent tensor size")


class Study(Run):
    def __init__(self, code):
        self.base = Run(CODE14)
        ref = json.loads(self.base.target.read_text(encoding="utf8"))
        require(fingerprint(ref) == REFERENCE_HASH and ref["config"] == self.base.config
                and ref["questions"] == NQUESTIONS and ref["videos"] == NVIDEOS,
                "Unexpected 014 report or protocol")
        self.expected_check = ref["verification"]
        self.name = f"ovo-rt-bt-full-fps0.5-modules-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "022" / self.name
        self.target = HERE / "results" / (self.name + ".json")
        self.videos, self.items = self.base.videos, self.base.items
        self.panel, self.expected = self.base.panel, self.base.expected
        params = self.base.config["methods"][OURS]
        require((params["window"], params["anchors"], params["budget"], params["recent_frames"],
                 params["cells"], params["max_windows"], params["lf_id"]) == (4,32,64,3,CELLS,64,198),
                "Expected the 014 32+32, Recent-3 E reference")
        self.config = dict(experiment="022", code=code, reference_code=CODE14,
                           reference_file=self.base.target.name, reference_sha256=REFERENCE_HASH,
                           reference_params=params, anchor_methods=list(SCORERS),
                           supplement_methods=list(FILLERS), window=WINDOW, budget=BUDGET, anchors=ANCHORS,
                           timing="synchronized, complete windows, rotated order, score/copy and CPU selection",
                           probe="Python+NumPy CPU stage at fifth full window, off clock",
                           sample_columns=list(COLUMNS), coverage_block_frames=BLOCK,
                           **{k: self.base.config[k] for k in (
                               "model", "model_revision", "dataset_revision", "annotation_revision",
                               "annotation_sha256", "precision", "fps", "decoder", "chunk", "seed",
                               "videos", "panel_indices", "torch", "transformers")})
        self.identity = fingerprint(self.config)

    def initialize(self, create=False):
        # Reuse the server checks if possible. On a fresh clone rebuild only CPU checks
        # in 022, keeping 014's identity so its content digest can be compared directly.
        inputs = copy.copy(self.base)
        try:
            checked = require_full(inputs)
            source = "014"
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            inputs.root = self.root / "inputs"
            if create:
                print("Rechecking AUTO-8 inputs under 022. No 014 inference.", flush=True)
                verify(inputs)
            checked = require_full(inputs)
            source = "022"
        require(all(checked[k] == self.expected_check[k] for k in ("digest", "videos", "frames", "questions"))
                and checked["frames"] == NFRAMES, "Input content differs from 014")
        self.verification = dict(checked, source=source)
        self.base.verified = inputs.verified
        self.verified = inputs.verified
        super().initialize(create=create)

    def validate(self, method, i, row):
        require(method == METHOD and row["run"] == self.identity and row["video"] == self.videos[i]
                and row["frames"] == self.expected[i] and row["gpu"] and row["gpu_class"] in ("idle","shared"),
                "Wrong video, version or GPU")
        ref = self.verified[i]
        require(row["input_digest"] == ref["digest"] and row["prefixes"] == ref["prefixes"],
                f"Input mismatch at video {i}")
        require(len(row["position_hashes"]) == len(ref["prefixes"])
                and all(len(x)==64 for x in row["position_hashes"]), "Incomplete sparse layout trace")
        validate_profile(row["profile"], row["frames"], ref["prefixes"])
        return row
