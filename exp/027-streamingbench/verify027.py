"""Validate every original prefix before timing. Explicitly audit the known H.264 failure."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
import traceback

from plan027 import BAD_VIDEO, SPECIAL, fingerprint, ov, require, save
from verify014 import auto_frames, build, file_info
from decode013 import measure, difference, prefixes
from stream import decode, sample


def packets(container, video, info, invalid):
    """A damaged packet must not end the stream or shift subsequent presentation times."""
    info.update(invalid_packets=[], corrupt_frames=0)
    for number, packet in enumerate(container.demux(video)):
        try:
            decoded = packet.decode()
        except invalid:
            info["invalid_packets"].append([number,packet.pts])
            continue
        for frame in decoded:
            info["corrupt_frames"] += int(frame.is_corrupt)
            yield frame


def audit332(path, end, info):
    import av
    with av.open(str(path)) as c:
        video = c.streams.video[0]
        ctx = video.codec_context
        ctx.thread_count = 8
        ctx.thread_type = "AUTO"
        origin = None if video.start_time is None else video.start_time*video.time_base
        last = None
        gap = 0.
        for frame in packets(c,video,info,av.error.InvalidDataError):
            require(frame.pts is not None,"sample_332 missing PTS")
            pts = frame.pts*frame.time_base
            if origin is None:
                origin = pts
            stamp = float(pts-origin)
            if stamp > end:
                break
            if last is not None:
                require(stamp>=last,"sample_332 non-monotonic PTS")
                gap = max(gap,stamp-last)
            last = stamp
            yield stamp,frame
        info.update(threads=ctx.thread_count,thread_type=str(ctx.thread_type),last_pts=last,max_gap_s=gap)
        require(last is not None and end-last <= 1/ov.FPS,
                f"sample_332: last decodable PTS {last}, last question {end}. "
                "Full run stopped. The fixed 499-video protocol requires start.sh --exclude-332.")


def special(path):
    # The evaluated index 331 refers to sample_333 in the fixed 499-video scope.
    return path.parent.name == BAD_VIDEO.split("/")[0] and path.name == "video.mp4"


def frames(i, path, end, info):
    if special(path):
        return sample(audit332(path,end,info),ov.FPS)
    return auto_frames(path,end,info)


def validate(path, target, identity, i, questions):
    error = target.with_suffix(".error")
    try:
        before = file_info(path)
        end = questions[-1]["time"]
        # 332 uses two independent packet-level AUTO-8 passes. All other inputs use
        # the original default-vs-AUTO-8 RGB/time check from 014.
        first,info = {},{}
        reference = frames(i,path,end,first) if special(path) else sample(decode(path,end),ov.FPS)
        a = measure(reference,questions)
        b = measure(frames(i,path,end,info),questions)
        mismatch = difference(a,b)
        require(mismatch is None and (not special(path) or first==info), f"{path}: decode mismatch {mismatch}")
        require(before == file_info(path), f"Changed during verification: {path}")
        ref = dict(index=i, run=identity, build=build(), source=before, info=info, samples=a["samples"],
                   prefixes=a["questions"], auto8_hash=fingerprint(b["samples"]))
        save(target, dict(ref, digest=fingerprint(ref)))
        error.unlink(missing_ok=True)
    except Exception:
        error.parent.mkdir(parents=True,exist_ok=True)
        error.write_text(traceback.format_exc(),encoding="utf8")
        raise


def args(run,i):
    qs = [dict(id=q["id"],time=q["time"]) for q in run.items[run.videos[i]]]
    return run.source(i),run.check_path(i),run.identity,i,qs


def read(run, i, versions):
    source,target,identity,_,qs = args(run,i)
    data = json.loads(target.read_bytes())
    digest = data.pop("digest")
    samples = data["samples"]
    require(data["index"] == i and data["run"] == identity and data["build"] == versions
            and data["source"] == file_info(source) and digest == fingerprint(data)
            and data["auto8_hash"] == fingerprint(samples) and prefixes(samples,qs) == data["prefixes"],
            f"Stale frame check for {source}")
    return dict(digest=fingerprint([identity,i,versions,data["auto8_hash"],data["info"]]),
                frames=len(samples),source=data["source"],info=data["info"],prefixes=data["prefixes"])


STALE = (OSError, ValueError, KeyError, TypeError, IndexError)


def verify_one(run,i):
    versions = build()
    try:
        return read(run,i,versions)
    except STALE:
        pass
    validate(*args(run,i))
    return read(run,i,versions)


def initialize(run,create=False):
    versions = build()
    run.initialize(create=create)
    total = len(run.videos)
    if create:
        if not run.exclude_332:
            verify_one(run,SPECIAL)
        todo = []
        for i in run.indices:
            try:
                read(run,i,versions)
            except STALE:
                todo.append(i)
        print(f"027 CPU checks {total-len(todo)}/{total}, {len(todo)} pending")
        if todo:
            jobs = int(os.getenv("VERIFY_WORKERS","8"))
            require(1 <= jobs <= 16, "VERIFY_WORKERS must be 1..16")
            jobs = min(jobs,max(1,len(os.sched_getaffinity(0))//8))
            failed = []
            with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = {pool.submit(validate,*args(run,i)):i for i in sorted(
                    todo,key=lambda j:-run.items[run.videos[j]][-1]["time"])}
                for n,f in enumerate(as_completed(futures), total-len(todo)+1):
                    try:
                        f.result()
                    except Exception as exc:
                        failed.append(run.videos[futures[f]])
                        print("027 validation failed",failed[-1],exc)
                    if n%10==0 or n==total:
                        print(f"027 checked {n}/{total}")
            require(not failed,f"STOP, failed inputs {failed}. No further exclusions.")
    run.verified = {i:read(run,i,versions) for i in run.indices}
    run.expected = {i:v["frames"] for i,v in run.verified.items()}
    require(len(run.expected)==total and sum(len(v["prefixes"]) for v in run.verified.values())==run.nquestions,
            "Incomplete input panel")
    run.verification = dict(build=versions,videos=total,questions=run.nquestions,frames=sum(run.expected.values()),
                            sample_332=None if run.exclude_332 else run.verified[SPECIAL]["info"],
                            digest=fingerprint([v["digest"] for v in run.verified.values()]))
    if create:
        save(run.root/"verification.json",run.verification)
        print("027 verified",run.verification)
