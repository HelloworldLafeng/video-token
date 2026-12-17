"""CPU-only full-panel validation, outside model timings."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
import traceback

from plan014 import CPU_AV, DECODER, FPS, NFRAMES, NQUESTIONS, NVIDEOS, file_info, fingerprint, require, save
from plan013 import verify_history
from decode013 import configured, difference, measure, prefixes
from stream import decode, sample


def build():
    import av
    import PIL
    require(av.__version__ == CPU_AV, "Use the video-token environment's CPU PyAV 13.1.0")
    return dict(av=av.__version__, libs={k:list(v) for k,v in av.library_versions.items()}, pillow=PIL.__version__)


def auto_frames(path, end, info):
    import av
    return sample(configured(av, path, end, DECODER, info), FPS)


def check_one(path, target, identity, entry):
    """One complete original pass and one AUTO-8 pass. Both rebuild RGB from the source."""
    error = target.with_suffix(".error")
    try:
        before = file_info(path)
        versions = build()
        questions = entry["questions"]
        end = questions[-1]["time"]
        reference = measure(sample(decode(path, end), FPS), questions)
        history = verify_history(entry, reference)
        info = {}
        candidate = measure(auto_frames(path, end, info), questions)
        reason = difference(reference, candidate)
        require(reason is None, f"{entry['video']}: {reason}")
        require(before == file_info(path), f"Video changed during validation: {path}")
        record = dict(run=identity, entry=entry, source=before, build=versions, history=history,
                      info=info, samples=reference["samples"], auto8_hash=fingerprint(candidate["samples"]),
                      prefixes=reference["questions"], default_s=reference["decode_s"], auto8_s=candidate["decode_s"])
        record["digest"] = fingerprint(record)
        save(target, record)
        error.unlink(missing_ok=True)
        return entry["index"]
    except Exception:
        error.parent.mkdir(parents=True, exist_ok=True)
        error.write_text(traceback.format_exc(), encoding="utf8")
        raise


def read_check(run, i, versions):
    record = json.loads(run.check_path(i).read_text(encoding="utf8"))
    digest = record.pop("digest")
    entry = run.entry(i)
    require(fingerprint(record) == digest and record["run"] == run.identity
            and record["entry"] == entry and record["build"] == versions
            and record["source"] == file_info(run.source(i)), f"Stale verification at {i}")
    samples = record["samples"]
    require(len(samples) == entry["frames"] and fingerprint(samples) == record["auto8_hash"]
            and prefixes(samples, entry["questions"]) == record["prefixes"],
            f"Invalid frame or prefix verification at {i}")
    # Bind measured rows to actual content, independent of a repeat validation's duration.
    return dict(digest=fingerprint([run.identity, entry, record["auto8_hash"]]),
                source=record["source"], prefixes=record["prefixes"],
                history=record["history"], frames=len(samples), info=record["info"])


def require_full(run):
    """Called by the controller, every GPU worker and the report path. No flag-only bypass."""
    versions = build()
    require(len(run.videos) == NVIDEOS, "Only the full roster is allowed")
    records = {i: read_check(run, i, versions) for i in range(NVIDEOS)}
    require(sum(x["frames"] for x in records.values()) == NFRAMES
            and sum(len(x["prefixes"]) for x in records.values()) == NQUESTIONS, "Incomplete AUTO-8 check")
    run.verified = records
    return dict(videos=len(records), frames=NFRAMES, questions=NQUESTIONS, build=versions,
                checked_012=sum(x["history"] == "all_question_prefixes" for x in records.values()),
                digest=fingerprint([v["digest"] for v in records.values()]))


def verify(run):
    versions = build()
    todo = []
    for i in range(len(run.videos)):
        try:
            read_check(run, i, versions)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            todo.append(i)
    total = len(run.videos)
    print(f"014 validation: {total-len(todo)}/{total} verified, {len(todo)} pending", flush=True)
    if todo:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        jobs = int(os.getenv("VERIFY_WORKERS", str(max(1, min(8, cpus//16)))))
        require(1 <= jobs <= 16, "VERIFY_WORKERS must be 1..16")
        failed = []
        done = total-len(todo)
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(check_one, run.source(i), run.check_path(i), run.identity, run.entry(i)):i
                       for i in sorted(todo, key=lambda k: -run.expected[k])}
            for task in as_completed(futures):
                try:
                    task.result()
                except Exception as exc:
                    failed.append(futures[task])
                    print(f"Validation failed at index {futures[task]}: {exc}", flush=True)
                else:
                    done += 1
                    if done % 10 == 0 or done == total:
                        print(f"014 validation: {done}/{total}", flush=True)
        require(not failed, f"STOP: {len(failed)} failed; see {run.root}/verified/*.error. No model launched.")
    summary = require_full(run)
    save(run.root/"verification.json", summary)
    print("014 validation passed", summary, flush=True)
    return summary
