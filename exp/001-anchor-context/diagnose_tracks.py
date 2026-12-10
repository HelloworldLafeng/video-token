"""Optional TAP-Vid-DAVIS diagnostic using exactly the main experiment's matcher."""
import argparse
import base64
import hashlib
import json
import os
import pickle
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from data import ROOT, dataset_dir
from engine import FPS, Reader
from evaluate import save
from selection import CELLS, SIDE, descriptors, neighbors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-fps", type=float, default=24)
    args = p.parse_args()
    directory = dataset_dir("tap-vid")
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "tapvid_davis.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve("https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip", part)
        os.replace(part, archive)
    # Only deserialize the exact published DAVIS archive (Google Storage content hash).
    digest = hashlib.md5()
    with archive.open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            digest.update(block)
    if base64.b64encode(digest.digest()) != b"p+eGoaXSa6lBt8EL7SHCDg==":
        raise ValueError(f"Official DAVIS archive checksum mismatch: {archive}")
    with zipfile.ZipFile(archive) as z:
        member, = [name for name in z.namelist() if name.split("/")[-1] == "tapvid_davis.pkl"]
        with z.open(member) as file:
            videos = pickle.load(file, encoding="latin1")
    reader = Reader()
    results = {}
    for name, example in videos.items():
        totals = dict(pairs=0, T0_hits=0, Tm_hits=0)
        xy = np.clip(np.floor(example["points"] * SIDE).astype(int), 0, SIDE-1)
        sample = np.unique(np.ceil(np.arange(0, len(example["video"]), args.source_fps/FPS)).astype(int))
        previous = None
        for t in sample[sample < len(example["video"])]:
            raw = reader.vision_grid([Image.fromarray(example["video"][t])])
            curr = descriptors(reader.model.apply_pooling(raw))[0]
            if previous is not None:
                ptime, prev = previous
                visible = ~np.logical_or(example["occluded"][:, t], example["occluded"][:, ptime])
                desc = np.stack([prev, curr])
                for point in np.flatnonzero(visible):
                    x, y = xy[point, t]
                    ref = xy[point, ptime]
                    target = neighbors(CELLS + y*SIDE + x, "Tm", desc)[0]
                    py, px = divmod(target, SIDE)
                    totals["pairs"] += 1
                    totals["T0_hits"] += int(np.linalg.norm([x-ref[0], y-ref[1]]) <= 1)
                    totals["Tm_hits"] += int(np.linalg.norm([px-ref[0], py-ref[1]]) <= 1)
            previous = (t, curr)
        results[name] = totals
    output = ROOT / "exp/001-anchor-context/results/tapvid-davis.json"
    output.parent.mkdir(exist_ok=True)
    counts = {k: sum(v[k] for v in results.values()) for k in ("pairs", "T0_hits", "Tm_hits")}
    save(output, dict(source_fps=args.source_fps, sampled_fps=FPS, counts=counts, per_video=results))
    print(json.dumps(counts), output)


if __name__ == "__main__":
    main()
