"""Experiment 008 uses 007's exact roster, visual memory and output validation."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "007-ovo-baselines"
sys.path.insert(0, str(PREVIOUS))
import protocol as ovo
from protocol import require, save

BASE_CODE = "b776f49176f67f3df579ca8873147f983bc32c54"
BASE_METHOD = "ours_recent3"
BASE_RESULT = PREVIOUS / "results" / "ovo-rt-bt-full-fps0.5-b776f49176.json"
SYSTEM = "You are a helpful assistant."
VARIANTS = {
    "B": dict(system=SYSTEM, image_newline=True),
    "C": dict(system=None, image_newline=False),
    "D": dict(system=SYSTEM, image_newline=False),
}
PREFIX_IDS = (151644, 8948, 715, 2610, 525, 264, 10950, 17847, 13, 151645, 151644, 872, 220)


def split_prompt(tokenizer, template, video_id, text, system):
    """Keep the same user turn as 007. Verify the token boundary, including whitespace."""
    chat = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
    if system:
        chat.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
    ids = tokenizer.apply_chat_template(chat, chat_template=template, tokenize=True, add_generation_prompt=True)
    require(ids.count(video_id) == 1, "Expected exactly one video sentinel")
    pos = ids.index(video_id)
    require(tuple(ids[:pos]) == (PREFIX_IDS if system else PREFIX_IDS[-3:]), "Unexpected chat prefix")
    return ids[:pos], ids[pos+1:]


def choice(labels, logits):
    require(len(logits) == len(labels) and all(math.isfinite(x) for x in logits), "Bad option logits")
    return labels[max(range(len(labels)), key=logits.__getitem__)]


class Study(ovo.Run):
    def __init__(self, code, limit=None):
        self.old = ovo.Run(BASE_CODE, 0.5, None)
        self.reference = json.loads(BASE_RESULT.read_text(encoding="utf8"))
        require(self.old.config == self.reference["config"], "007 configuration or roster changed")
        self.items, self.fps = self.old.items, self.old.fps
        self.videos = self.old.videos[:limit]
        self.full = limit is None
        require(limit is None or 1 <= limit <= len(self.old.videos), "Invalid LIMIT_VIDEOS")
        scope = "full" if self.full else f"first-{limit}"
        self.name = f"ovo-rt-bt-{scope}-fps0.5-BCD-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "008" / self.name
        self.target = HERE / "results" / (self.name + ".json") if self.full else self.root / "smoke.json"
        self.config = dict(self.old.config, experiment="008", code=code, scope=scope, videos=self.videos,
                           methods={BASE_METHOD: ovo.PARAMS[BASE_METHOD]}, upstream={},
                           baseline_code=BASE_CODE, baseline_file=BASE_RESULT.name,
                           readouts=VARIANTS, video_passes=1)
        self.identity = ovo.digest(json.dumps(self.config, sort_keys=True).encode())

    def file(self, i):
        return self.path(BASE_METHOD, i)

    def validate(self, method, i, row):
        super().validate(method, i, row)
        qs = self.items[self.videos[i]]
        for a, q in zip(row["questions"], qs):
            reads = a["readouts"]
            require(set(reads) == set(VARIANTS) and a["prediction"] == reads["D"]["prediction"],
                    f"Wrong readouts: {q['id']}")
            for arm, record in reads.items():
                require(record["prediction"] == choice(ovo.letters(q), record["logits"]),
                        f"Prediction/logit mismatch: {q['id']} {arm}")
        return row
