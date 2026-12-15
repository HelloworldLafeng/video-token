"""Causal, single-pass OVO replay. The next frame is never converted or encoded early."""
import hashlib
import math
import struct

from protocol import CHUNK, require


def sample(decoded, fps):
    tick = 0
    for stamp, frame in decoded:
        if stamp + 1e-9 < tick / fps:
            continue
        yield stamp, frame
        tick = math.floor((stamp + 1e-9) * fps) + 1


def decode(path, end_time):
    import av
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        origin = None if video.start_time is None else video.start_time * video.time_base
        for frame in container.decode(video):
            require(frame.pts is not None, f"Missing timestamp: {path}")
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            stamp = float(pts - origin)
            if stamp > end_time:
                break
            yield stamp, frame


def replay(backend, frames, questions, clock, video):
    """Synchronized model service time, excluding waiting for real-time playback."""
    start = clock()
    backend.reset(video)
    write_s = clock() - start
    pending, rows = [], []
    trace = hashlib.sha256()
    seen, last = 0, -1.

    def flush():
        nonlocal write_s
        if pending:
            t = clock()
            backend.write(pending)
            pending.clear()
            write_s += clock() - t

    def before(stamp):
        while len(rows) < len(questions) and questions[len(rows)]["time"] < stamp:
            q = questions[len(rows)]
            require(seen and last <= q["time"], f"No valid video prefix: {q['id']}")
            t = clock()
            flush()
            ready = clock()
            # No task, ground truth or future questions reach the backend.
            pred = backend.answer({k: q[k] for k in ("id", "text", "options")})
            elapsed = clock() - t
            rows.append(dict(id=q["id"], task=q["task"], time=q["time"], answer=q["answer"],
                             prediction=pred, frames=seen, last_pts=last, prefix=trace.hexdigest(),
                             flush_s=ready-t, response_s=elapsed, **backend.read_stats()))

    for stamp, frame in frames:
        require(stamp >= last, "Presentation timestamps out of order")
        before(stamp)
        if len(rows) == len(questions):
            break
        pending.append(frame.to_image().convert("RGB"))
        trace.update(struct.pack("<d", stamp))
        last = stamp
        seen += 1
        if seen % CHUNK == 0:
            flush()
    before(float("inf"))
    return dict(frames=seen, questions=rows, write_s=write_s, kv_s=backend.kv_s,
                compression_s=backend.compression_s, wall_s=clock()-start)
