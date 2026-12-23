"""Only fetch pinned Real-Time videos. Extract one archive at a time."""
import os
import shutil
import sys
from urllib.parse import quote
import zipfile

import requests

from plan027 import ANN, DATA, HERE, ROOT, SB_CSV, SB_REV, SPECIAL, VIDEOS, Run, ovo, require
import download as dl

# First sample -> bytes and SHA-256 from the locked LFS manifest. Audit 332 first.
PACKS = {
    301:(16909427777,"d627530553789f0dc4c948fb39ce1cff3c88a9fa47aa8e385da54566f5dde10e"),
    1:(9080551796,"39f8e42130424bddfa8c298be882b21fa3e818318e9782e28ef705851c0c82c5"),
    51:(8708188924,"6a2b3317008e2f2c4cb30046bf74fedb5c8a75e18b6a042a0949c6032224a934"),
    101:(8218047488,"6fdc44e97d1888b471b2d7f55dddace16291c04fdfcaab10433b35fb315bb8b3"),
    151:(17984397733,"ce4c47e4161a5502f25e9fe9b7ee3929aa839b6916777e3614a81fa31def4472"),
    251:(18838513104,"776f78a9338aaa72ed2e8c99a10eeced813c8499988bda29f4205c542a8a577a"),
    351:(17902292310,"d46eb244909af5a06cf5243d691a8544cd000ea2d096ef5a7c45e951cb94aa15"),
    401:(18224908176,"71e011d82b559534adc877d78d11e570b20a7fce015963ce35753d6b923dfa52"),
    451:(13468580983,"63a6df5db049b3fd841e37bd8772e59e90654e1bd5214cba0332745a3feb5477"),
    201:(2230277873,"b7946e8b678fbf704b9816fa708e6febb77f5c37a7ad884084adf858f5d20dbf"),
}
STAGE = DATA/".archives"/"027"


def ready(path):
    return path.is_file() and path.stat().st_size > 0


def fetch(session, name, target, size, sha, reserve):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        dl.check_file(target,sha,size)
        return
    endpoint = (os.getenv("HF_ENDPOINT") or (ROOT/"scripts/hf-endpoint").read_text().strip()).rstrip("/")
    url = f"{endpoint}/datasets/mjuicem/StreamingBench/resolve/{SB_REV}/{quote(name)}"
    part = target.with_name(target.name+".part")
    offset = part.stat().st_size if part.exists() else 0
    require(offset <= size and not part.is_symlink(), f"Invalid partial: {part}")
    dl.check_space(target.parent, size-offset, reserve)
    print(f"027 {name} {offset/dl.MIB:.0f}/{size/dl.MIB:.0f} MiB via {endpoint}")
    dl.retry(lambda: dl.transfer(session, url, part, size, reserve, 0))
    dl.check_file(part,sha,size)
    os.replace(part,target)


def unpack(archive, videos, keys, reserve):
    with zipfile.ZipFile(archive) as z:
        entries = [(z.getinfo(key), videos/key) for key in keys]
        dl.check_space(videos, sum(info.file_size for info,_ in entries), reserve)
        for info,target in entries:
            require(info.file_size > 0 and not target.is_symlink() and not ready(target),
                    f"Refusing to overwrite existing video: {target}")
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp = target.with_suffix(".mp4.027.part")
            require(not tmp.is_symlink() and tmp.resolve().is_relative_to(videos.resolve()),
                    f"Unexpected extraction path: {tmp}")
            with z.open(info) as src, tmp.open("wb") as dst:
                while chunk := src.read(4*dl.MIB):
                    dl.check_space(videos,len(chunk),reserve)
                    dst.write(chunk)
            require(tmp.stat().st_size == info.file_size, f"Incomplete member {info.filename}")
            os.replace(tmp,target)


def restore(code):
    from verify027 import verify_one
    reserve = int(os.getenv("SB_RESERVE_GIB","40"))*dl.GIB
    require(reserve >= 0, "Invalid SB_RESERVE_GIB")
    videos = DATA/"videos"
    videos.mkdir(parents=True,exist_ok=True)
    with requests.Session() as session:
        session.auth = lambda r:r  # Public split. No token, including netrc credentials.
        fetch(session,SB_CSV,DATA/SB_CSV,753115,ANN,reserve)
        run = Run(code)
        run.initialize(create=True)
        print(f"027 {sum(ready(run.source(i)) for i in run.indices)}/{VIDEOS} videos ready, "
              f"free={shutil.disk_usage(DATA).free/dl.GIB:.1f} GiB reserve={reserve/dl.GIB:.0f} GiB")
        for first,(size,sha) in PACKS.items():
            name = f"Real-Time Visual Understanding_{first}-{first+49}.zip"
            keys = [run.videos[i] for i in range(first-1,first+49) if not ready(run.source(i))]
            # Only remove a temporary pack owned by this downloader. Never unlink the old cache.
            ours = STAGE/name
            if keys:
                previous = STAGE.parent/name
                if ready(previous) and previous.stat().st_size == size:
                    dl.check_file(previous,sha,size)
                    archive = previous
                else:
                    fetch(session,name,ours,size,sha,reserve)
                    archive = ours
                print(f"027 extracting {len(keys)} videos from {name}")
                unpack(archive,videos,keys,reserve)
                if archive == ours:
                    archive.unlink()
            elif ours.is_file():
                # Interrupted between publishing the final MP4 and releasing this pack.
                dl.check_file(ours,sha,size)
                ours.unlink()
            print(f"027 ready {first}–{first+49}, free={shutil.disk_usage(DATA).free/dl.GIB:.1f} GiB")
            if first == 301:
                ref = verify_one(run,SPECIAL)
                print("027 sample_332 validation",ref["frames"],"frames",ref["info"])
    return run


def prepare(code):
    import fcntl
    ovo.ASSETS.mkdir(parents=True,exist_ok=True)
    with (ovo.ASSETS/".prepare-001.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run = restore(code)
        # These helpers are deliberately separate from the old OVO/MLVU download entry points.
        sys.path.insert(1,str(HERE.parent/"023-mlvu"))
        from assets023 import ensure_model
        from assets024 import fetch_qwen, fetch_hermes
        from execute014 import prepare_sources
        ensure_model()
        prepare_sources()
        fetch_hermes()
        fetch_qwen()
        print("027 two backbones and upstream sources ready")
    return run
