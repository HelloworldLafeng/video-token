"""Pinned inputs, per-run ownership ledger and narrowly scoped release after archival."""
from collections import Counter
import json
import os
import re
import shutil
import sys
from urllib.parse import urlsplit

from plan023 import BATCHES, DATA, HERE, ROOT, TASK_COUNTS, dl, ovo, require, roster

MIRROR = "https://hf-mirror.com"


class MirrorFiles:
    """Only attach a separately supplied token to this dataset's pinned file requests."""
    def __init__(self, endpoint, token):
        require(endpoint == MIRROR, "镜像认证仅限 https://hf-mirror.com")
        require(re.fullmatch(r"hf_[A-Za-z0-9_-]+", token), "未取得专用镜像令牌，请重新启动")
        self.token = token

    def __call__(self, request):
        parts = urlsplit(request.url)
        prefix = f"/datasets/{dl.REPO}/resolve/{dl.REV}/MLVU/"
        if (parts.scheme == "https" and parts.netloc == "hf-mirror.com" and
                request.method in ("GET", "HEAD") and parts.path.startswith(prefix)):
            request.headers["Authorization"] = "Bearer " + self.token
        return request


def configure_auth(session, endpoint):
    mode = os.environ.pop("MLVU_MIRROR_AUTH", None)
    if mode is not None:
        require(mode == "fd3" and endpoint == MIRROR, "镜像令牌与端点不匹配")
        with os.fdopen(3, "r", encoding="ascii") as source:
            session.auth = MirrorFiles(endpoint, source.readline().strip())
        print("023 使用专用镜像令牌，仅用于 hf-mirror.com 的 MLVU 文件请求")
    elif endpoint == dl.OFFICIAL:
        from huggingface_hub import get_token
        token = get_token()
        if token:
            session.headers["Authorization"] = "Bearer " + token


def ensure_model():
    index = ovo.MODEL/"model.safetensors.index.json"
    files = ["config.json", "tokenizer.json", "chat_template.json", "video_preprocessor_config.json",
             "video_processor/preprocessor_config.json", "preprocessor_config.json", "tokenizer_config.json"]
    if index.is_file() and index.stat().st_size:
        files.extend(set(json.loads(index.read_bytes())["weight_map"].values()))
        if all((ovo.MODEL/name).is_file() and (ovo.MODEL/name).stat().st_size for name in files):
            return
    sys.path.insert(0, str(HERE.parent/"001-anchor-context"))
    try:
        from prepare import prepare_model
        prepare_model()
    finally:
        sys.path.pop(0)


def cache():
    return DATA/f"manifest-{dl.REV}.json"


def cached_roster():
    require(cache().is_file(), "No validated metadata for 023")
    return roster(dl.manifest(None, None, cache(), False))


def describe_roster(batches):
    counts = Counter(q["task"] for groups in batches.values() for qs in groups.values() for q in qs)
    require(counts == TASK_COUNTS, f"023 题量与锁定版本不匹配 {dict(counts)}")
    print(f"023 标注校验通过，共 {sum(counts.values())} 题")
    for name, groups in batches.items():
        questions = [q for qs in groups.values() for q in qs]
        print(f"023 {name}: {len(groups)} unique annotated clips, {len(questions)} questions")
        for q in questions:
            if q["blank_options"] or q["duplicate_answer"]:
                print(f"023 保留原题 {q['id']}  "
                      f"空选项={','.join(q['blank_options']) or '无'}  多个匹配={q['duplicate_answer']}")


def get_inputs(session, endpoint, reserve):
    configure_auth(session, endpoint)
    print("023 正在检查 MLVU 文件清单", urlsplit(endpoint).hostname)
    rows = dl.manifest(session, endpoint, cache(), True)
    annotations = [r for r in rows if r[0].startswith("MLVU/json/")]
    plan = list(dl.make_plan(DATA, annotations, dl.tasks("mc")))
    require(len(plan) == 7, "Expected seven distinct annotations")
    needed = sum(entry[-1] for entry in plan)
    if needed:
        dl.check_space(DATA, needed, reserve)
    dl.prepare(session, endpoint, DATA, plan, reserve, 0)
    batches = roster(rows)
    describe_roster(batches)
    return rows, batches


def stamp(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def owned_path(root, name, batch):
    parts = name.split("/")
    require(len(parts) == 4 and parts[:2] == ["MLVU", "video"] and parts[2] in BATCHES[batch]
            and parts[3].endswith(".mp4") and "\\" not in name, f"Unexpected video name: {name}")
    path = root/name
    require(not path.is_symlink() and path.resolve() == path and not path.is_mount()
            and path.parent.stat().st_dev == root.stat().st_dev, f"Unexpected mount or link: {path}")
    return path


def fetch_batch(run, rows, session, endpoint, reserve, rate):
    videos = [r for r in rows if r[0].startswith("MLVU/video/")]
    plan = list(dl.make_plan(DATA, videos, dl.tasks("batch-"+run.batch)))
    needed = sum(entry[-1] for entry in plan)
    print(f"023 batch {run.batch} needs {needed/dl.GIB:.2f} GiB, reserve {reserve/dl.GIB:.1f} GiB")
    dl.check_space(DATA, needed, reserve)
    # Reject symlinked subdirectories before writing or recording any files.
    for _, _, targets, existing, _, _ in plan:
        for p in targets + existing:
            require(p.resolve() == p, f"Unexpected link: {p}")
    with (run.root/"created.jsonl").open("a", encoding="utf8") as log:
        def created(path):
            name = path.relative_to(DATA).as_posix()
            owned_path(DATA, name, run.batch)
            entry = [run.identity, str(DATA), name, stamp(path)]
            print(json.dumps(entry), file=log, flush=True)
        dl.prepare(session, endpoint, DATA, plan, reserve, rate, on_link=created)


def release_files(run, rows, root=DATA):
    """Called only after read-back verification of local archives and a confirmed remote commit."""
    ledger = run.root/"created.jsonl"
    if not ledger.is_file():
        print(f"No locally created batch {run.batch} files recorded, keeping all videos")
        return
    pinned = {name: (size, key) for name, size, key in rows}
    records = {}
    for line in ledger.read_text(encoding="utf8").splitlines():
        identity, directory, name, initial = json.loads(line)
        require(identity == run.identity and directory == str(root) and name in pinned,
                "Unknown release ledger entry")
        records[name] = initial
    targets = []
    checked = set()
    for name, initial in records.items():
        path = owned_path(root, name, run.batch)
        if not path.exists():
            continue
        require(path.is_file() and stamp(path) == initial, f"File replaced, refusing to remove: {name}")
        size, key = pinned[name]
        inode = (*initial[:2], key)
        if inode not in checked:
            dl.check_file(path, key, size)
            checked.add(inode)
        targets.append((name, initial))
    for name, initial in targets:
        path = owned_path(root, name, run.batch)
        require(stamp(path) == initial, f"File changed: {name}")
        path.unlink()
    print(f"Released {len(targets)} verified new batch {run.batch} MP4 paths. "
          f"Free {shutil.disk_usage(root).free/dl.GIB:.1f} GiB. Annotations and outputs kept.")
