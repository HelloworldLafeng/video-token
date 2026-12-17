"""One short-lived decoder worker. No model, dataset-wide evaluation or torch import."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from time import perf_counter

from plan013 import CPU, CPU_AV, DEPS, FPS, GPU_AV, METHODS, require
from stream import decode, sample


def configured(av, path, end_time, method, info):
    """007 decode loop with only the backend changed. Keep exact rational timestamp arithmetic."""
    opts = {}
    if method == "nvdec":
        from av.codec.hwaccel import HWAccel, hwdevices_available
        require("cuda" in hwdevices_available(), "This FFmpeg build does not support CUDA")
        opts["hwaccel"] = HWAccel("cuda", device="0", allow_software_fallback=False)
    with av.open(str(path), **opts) as container:
        video = container.streams.video[0]
        ctx = video.codec_context
        if method == "nvdec":
            require(ctx.is_hwaccel, "No hardware context for selected video stream")
        else:
            ctx.thread_count = CPU[method]
            ctx.thread_type = "AUTO"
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
        info.update(threads=ctx.thread_count, thread_type=str(ctx.thread_type))
        if method == "nvdec":
            require(ctx.is_hwaccel, "Hardware decoding did not remain enabled")
            info["hardware"] = True


def prefixes(samples, questions):
    trace = hashlib.sha256()
    out = []
    n = 0
    for q in questions:
        while n < len(samples) and samples[n][0] <= q["time"]:
            trace.update(struct.pack("<d", samples[n][0]))
            n += 1
        require(n > 0, f"No sample before question {q['id']}")
        out.append(dict(id=q["id"], time=q["time"], frames=n, last_pts=samples[n-1][0],
                        prefix=trace.hexdigest()))
    require(n == len(samples), "Decoded past the last question")
    return out


def measure(iterator, questions, source_format=None):
    # DecodeTimer in 009/012 times next(sample(...)), including open and final StopIteration.
    decode_s = rgb_s = 0.
    samples = []
    formats = set()
    while True:
        start = perf_counter()
        item = next(iterator, None)
        decode_s += perf_counter() - start
        if item is None:
            break
        stamp, frame = item
        require(not samples or samples[-1][0] <= stamp, "Non-monotonic sampled PTS")
        fmt = frame.format.name
        formats.add(fmt)
        start = perf_counter()
        # NVDEC may return semi-planar surfaces. Match the source layout before 007's RGB conversion.
        if (fmt, source_format) in (("nv12", "yuv420p"), ("p010le", "yuv420p10le")):
            frame = frame.reformat(format=source_format)
        image = frame.to_image().convert("RGB")
        rgb_s += perf_counter() - start
        # Never charge verification or JSON writes to either timing component.
        samples.append([stamp, image.width, image.height, hashlib.sha256(image.tobytes()).hexdigest()])
        del item, image, frame
    require(samples and decode_s > 0 and rgb_s > 0, "Empty measurement")
    return dict(decode_s=decode_s, rgb_s=rgb_s, formats=sorted(formats),
                samples=samples, questions=prefixes(samples, questions))


def difference(ref, trial):
    a, b = ref["samples"], trial["samples"]
    if len(a) != len(b):
        return f"frame_count {len(b)} vs {len(a)}"
    for i, (old, new) in enumerate(zip(a, b)):
        if struct.pack("<d", old[0]) != struct.pack("<d", new[0]):
            return f"PTS at {i}: {new[0]} vs {old[0]}"
        if old[1:3] != new[1:3]:
            return f"size at {i}: {new[1:3]} vs {old[1:3]}"
        if old[3] != new[3]:
            return f"RGB at {i}, PTS={old[0]}"
    if trial["questions"] != ref["questions"]:
        return "question prefix mismatch"
    return None


def run(av, path, questions, method):
    require(method in METHODS, "Unsupported backend")
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        ctx = video.codec_context
        info = dict(codec=ctx.name, size=[ctx.width, ctx.height], threads=ctx.thread_count,
                    thread_type=str(ctx.thread_type), hardware=False, av=av.__version__,
                    source_format=ctx.format.name if ctx.format else None)
    end = questions[-1]["time"]
    def frames():
        source = decode(path, end) if method == "default" else configured(av, path, end, method, info)
        return sample(source, FPS)

    # Import libraries and touch the first frame once outside the measured pass.
    warm = frames()
    try:
        next(warm)[1].to_image().convert("RGB")
    finally:
        warm.close()
    result = measure(frames(), questions, info["source_format"] if method == "nvdec" else None)
    require(info["hardware"] == (method == "nvdec"), "Unexpected decoder backend")
    return dict(result, method=method, info=info)


if __name__ == "__main__":
    method = sys.argv[1]
    if method == "nvdec":
        sys.path.insert(0, str(DEPS))
    import av
    require(av.__version__ == (GPU_AV if method == "nvdec" else CPU_AV), "Unexpected PyAV version")
    job = json.load(sys.stdin)
    print(json.dumps(run(av, Path(job["path"]), job["questions"], method), allow_nan=False))
