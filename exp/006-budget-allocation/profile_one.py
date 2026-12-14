"""Optional single-policy latency and GPU memory measurements, outside main results."""
import json
import sys
import time

import torch

from policies import History, METHODS
from protocol import ROOT, Run, save
from worker import engine, evaluate


def main():
    revision = sys.argv[1]
    run = Run(revision, int(sys.argv[2]))
    reader = engine.Reader()
    root = ROOT / "assets/runs/006" / ("profile-" + run.name)
    root.mkdir(parents=True, exist_ok=True)
    # Warm both score paths, including the vision-only branch.
    first = run.videos[0]
    evaluate(reader, first, run.items[first][:1], History(first, ("key_key", "time_time"), (42,)))
    rows = {m: [] for m in METHODS}
    for i, video in enumerate(run.videos):
        for m in METHODS[i % len(METHODS):] + METHODS[:i % len(METHODS)]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            rec = evaluate(reader, video, run.items[video], History(video, (m,), (42,)))
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated()
            rows[m].append(dict(video=video, wall_seconds=seconds, peak_cuda_allocated_bytes=peak,
                                qa_seconds=rec["qa_seconds"], diagnostics=rec["diagnostics"]))
            print(video, m, seconds, peak)
    duration = sum(run.items[v][-1]["time"] for v in run.videos)
    summary = {}
    for m, entries in rows.items():
        elapsed = sum(r["wall_seconds"] for r in entries)
        summary[m] = dict(seconds=elapsed,
                          qa_seconds=sum(r["qa_seconds"] for r in entries),
                          seconds_per_video_minute=60*elapsed/duration if duration else None,
                          peak_cuda_allocated_bytes=max(r["peak_cuda_allocated_bytes"] for r in entries))
    save(root/"profile.json", dict(code=revision, gpu=torch.cuda.get_device_name(),
                                   videos=run.videos, video_seconds=duration,
                                   seed=42, torch=str(torch.__version__), summary=summary, rows=rows))
    print(json.dumps(summary, indent=2), root/"profile.json")


if __name__ == "__main__":
    main()
