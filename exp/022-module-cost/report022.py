"""Window-weighted measurements, with separate state and incremental allocation fields."""
from collections import Counter
import csv
import io
import os

import numpy as np

from plan022 import (ANCHORS, BLOCK, COLUMNS, FILLERS, METHOD, METHODS, NFRAMES, NQUESTIONS,
                     NVIDEOS, OURS, SCORERS, WINDOW, require, save)


def outputs(run):
    return [run.target, run.target.with_suffix(".csv"), run.target.with_suffix(".npz")]


def packed(rows):
    profiles = [row["profile"] for row in rows]
    windows = [p["windows"] for p in profiles]
    blocks = [len(p["coverage"]["sweep"]) for p in profiles]
    data = np.stack([np.asarray([x for p in profiles for x in p["measurements"][m]], dtype=np.int64)
                     for m in METHODS], axis=1)
    coverage = np.stack([np.asarray([x for p in profiles for x in p["coverage"][m]], dtype=np.uint16)
                         for m in FILLERS], axis=1)
    probes = np.array([[p["host_probe"].get(m) if p["host_probe"].get(m) is not None else -1
                        for m in METHODS] for p in profiles], dtype=np.int64)
    return dict(methods=np.array(METHODS), columns=np.array(COLUMNS), fillers=np.array(FILLERS),
                measures=data, video_index=np.repeat(np.arange(len(profiles), dtype=np.int32), windows),
                coverage=coverage, block_video_index=np.repeat(np.arange(len(profiles), dtype=np.int32), blocks),
                cpu_traced_peak_bytes=probes)


def stats(rows, arrays):
    require(len({r["profile"]["dim"] for r in rows}) == 1, "Feature dimension drift")
    table = {}
    for i, method in enumerate(METHODS):
        x = arrays["measures"][:,i,:]
        total_ms = (x[:,0] + x[:,1]) / 1e6
        state = [row["profile"]["state_bytes"][method] for row in rows if row["profile"]["windows"]]
        require(all(s == state[0] for s in state), "Cross-window state size changed")
        probes = arrays["cpu_traced_peak_bytes"][:,i]
        probes = probes[probes >= 0]
        entry = dict(stage="Anchor" if method in SCORERS else "Sweep", windows=len(x),
                     score_or_copy_ms=float(x[:,0].mean()/1e6), selection_ms=float(x[:,1].mean()/1e6),
                     total_ms=float(total_ms.mean()), median_ms=float(np.median(total_ms)),
                     p95_ms=float(np.percentile(total_ms, 95)), peak_extra_gpu_bytes=int(x[:,2].max()),
                     history_gpu_bytes=state[0]["gpu"], history_cpu_bytes=state[0]["cpu"],
                     fixed_prefix_gpu_bytes=state[0]["fixed_prefix_gpu"],
                     to_host_bytes=int(x[0,3]), cpu_probe_count=len(probes),
                     cpu_traced_peak_bytes=int(probes.max()) if len(probes) else None)
        if method in FILLERS and len(arrays["coverage"]):
            unique = float(arrays["coverage"][:,FILLERS.index(method)].mean())
            entry.update(coverage_16=unique, repeat_pct=100*(1 - unique/(ANCHORS*BLOCK//WINDOW)))
        table[method] = entry
    for name, entry in table.items():
        ref = "anchor" if name in SCORERS else "sweep"
        entry["time_over_vaster_module"] = entry["total_ms"] / table[ref]["total_ms"]
    return table


def compare_layouts(run, rows):
    # Optional cross-run check, never used to filter windows or rerun an old model.
    checked = 0
    changed, unavailable = [], []
    for i, row in enumerate(rows):
        try:
            old = run.base.read(OURS, i)
            require(old["video"] == row["video"], "Unpaired video")
            pairs = list(zip(old["questions"], row["position_hashes"], strict=True))
            mismatches = [q["id"] for q, digest in pairs if q["base_positions_sha256"] != digest]
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            unavailable.append(i)
            continue
        changed.extend(mismatches)
        checked += len(pairs)
    return dict(checked_questions=checked, different_ids=changed, unavailable_videos=unavailable)


def summarize(run):
    rows = [run.read(METHOD, i) for i in range(NVIDEOS)]
    arrays = packed(rows)
    frames = sum(r["frames"] for r in rows)
    questions = sum(len(r["prefixes"]) for r in rows)
    windows = sum(n//WINDOW for n in run.expected)
    blocks = sum(n//BLOCK for n in run.expected)
    require(frames == NFRAMES and questions == NQUESTIONS and windows > 0
            and arrays["measures"].shape == (windows,len(METHODS),len(COLUMNS))
            and arrays["coverage"].shape == (blocks,len(FILLERS)), "Incomplete 022")
    table = stats(rows, arrays)
    layout = compare_layouts(run, rows)
    if layout["different_ids"]:
        print("Check selection differences vs 014 before citing:", len(layout["different_ids"]))
    result = dict(config=run.config, verification=run.verification, videos=NVIDEOS, frames=frames,
                  questions=questions, windows=windows, blocks=blocks, layout_014=layout,
                  previews=sum(len(r["profile"]["previews"]) for r in rows),
                  feature_dim=rows[0]["profile"]["dim"], table=table,
                  gpu_types=sorted({r["gpu"] for r in rows}), torch_versions=sorted({r["torch"] for r in rows}),
                  gpu_classes=dict(Counter(r["gpu_class"] for r in rows)),
                  video_gpu=[r["gpu_index"] for r in rows], video_class=[r["gpu_class"] for r in rows])
    buf = io.StringIO()
    fields = ["method", *table["sweep"]]
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for method in METHODS:
        writer.writerow(dict(method=method, **table[method]))
    target, csv_path, npz_path = outputs(run)
    save(target, result)
    for path in (csv_path, npz_path):
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        if path == csv_path:
            tmp.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
        else:
            with tmp.open("wb") as f:
                np.savez_compressed(f, **arrays)
        tmp.replace(path)
    print(buf.getvalue(), "022 saved", target, flush=True)
    return result
