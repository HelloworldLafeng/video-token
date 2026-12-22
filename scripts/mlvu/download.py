"""Prepare complete MLVU-Dev tasks on one filesystem. No model or GPU required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import quote, urlsplit

import requests


SCRIPTS = Path(__file__).resolve().parents[1]
OFFICIAL = "https://huggingface.co"
REPO = "MLVU/MVLU"  # Official Dev repository, with this spelling.
REV = "06ddc388aa34746b3abba77972b7a7dfd977f7a3"
MANIFEST_SHA256 = "e574bf18104cb40bdddf8737562d9e6dea5acefafdda94a9aed1400498aa0e2a"
GROUPS = {"batch-a": "245", "batch-b": "1367", "mc": "1234567", "all": "123456789"}
MIB, GIB = 2**20, 2**30


def tasks(value):
    numbers = GROUPS[value] if value in GROUPS else value.split(",")
    if not set(numbers) <= set(GROUPS["all"]):
        raise argparse.ArgumentTypeError("请选择 batch-a / batch-b / mc / all 或任务号，如 2,4,5")
    return set(numbers)


def failure_info(err):
    # URLs may contain signed query strings. Never log raw requests, headers or proxy values.
    url = getattr(getattr(err, "request", None), "url", "")
    host = urlsplit(url).hostname if isinstance(url, str) else None
    code = err.response.status_code if err.response is not None else None
    detail = f"HTTP {code}" if code else type(err).__name__
    return f"{host or '网络'} {detail}"


def retry(operation):
    for attempt in range(7):
        try:
            return operation()
        except requests.RequestException as err:
            code = err.response.status_code if err.response is not None else None
            info = failure_info(err)
            if code in (401, 403):
                hint = ("请确认已在 HF 获得 MLVU/MVLU 访问权，且令牌有读取权限。"
                        if err.response.headers.get("X-Error-Code") == "GatedRepo"
                        else "请检查令牌权限、请求端点和下载服务的响应。")
                raise RuntimeError(f"{info} 访问被拒。{hint}") from None
            if attempt == 6 or (code and code not in (408, 429) and code < 500):
                raise RuntimeError(f"网络请求失败，{info}") from None
            delay = 5 * 2**attempt
            if code == 429:
                wait = err.response.headers.get("Retry-After", "")
                delay = max(delay, int(wait) if wait.isdigit() else 60)
            print(f"{info}，{delay} 秒后重试 {attempt + 1}/6")
            time.sleep(delay)


def manifest(session, endpoint, cache, save):
    if cache.is_file():
        rows = json.loads(cache.read_bytes())
    else:
        if os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
            raise RuntimeError("离线模式下缺少 MLVU 清单")

        def query():
            url = f"{endpoint}/api/datasets/{REPO}/revision/{REV}?blobs=true"
            with session.get(url, timeout=(20, 90)) as response:
                response.raise_for_status()
                return response.json()

        meta = retry(query)
        if meta["sha"] != REV:
            raise RuntimeError("MLVU 版本不匹配")
        rows = sorted((e["rfilename"], e["size"], e.get("lfs", {}).get("sha256", e["blobId"]))
                      for e in meta["siblings"] if e["rfilename"].startswith("MLVU/"))
    raw = json.dumps(rows, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise RuntimeError("MLVU 文件清单与锁定版本不匹配")
    if save and not cache.exists():
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(cache)
    return rows


def make_plan(root, rows, selected):
    # Each digest has all known paths (including other tasks) and the paths requested now.
    groups = {}
    for name, size, key in rows:
        known, wanted = groups.setdefault((key, size), ([], []))
        path = root / name
        known.append(path)
        if name.split("/")[2][0] in selected:
            wanted.append(path)
    for (key, size), (known, wanted) in groups.items():
        if not wanted:
            continue
        existing = [p for p in known if p.is_file()]
        part = root / ".partial" / (key + ".part")
        offset = part.stat().st_size if part.exists() else 0
        if offset > size or any(p.stat().st_size != size for p in existing):
            raise RuntimeError(f"文件大小异常，请人工核对 {existing or part}")
        yield key, size, wanted, existing, part, 0 if existing else size - offset


def check_file(path, key, size):
    if path.stat().st_size != size:
        raise RuntimeError(f"文件大小不匹配 {path}")
    # Small JSON annotations use Git blob IDs, videos use LFS SHA-256.
    digest = hashlib.sha256() if len(key) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * MIB), b""):
            digest.update(chunk)
    if digest.hexdigest() != key:
        raise RuntimeError(f"内容校验失败，已保留原文件，请核对 {path}")


def check_space(path, needed, reserve):
    free = shutil.disk_usage(path).free
    if free < needed + reserve:
        raise RuntimeError(f"剩余 {free/GIB:.2f} GiB，需写入 {needed/GIB:.2f} GiB 并预留 "
                           f"{reserve/GIB:.1f} GiB。已停止，原文件和断点均保留。")


def transfer(session, url, part, total, reserve, rate):
    offset = part.stat().st_size if part.exists() else 0
    if offset == total:
        return
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with session.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise RuntimeError("响应经过压缩，无法安全续传")
        if response.status_code == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{total-1}/{total}":
                raise RuntimeError("续传位置不匹配，已保留断点")
            skip = 0
        elif response.status_code == 200 and "Content-Range" not in response.headers:
            skip = offset  # A proxy may ignore Range. Never append a second prefix.
        else:
            raise RuntimeError("下载端点未返回预期的文件响应")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != total - offset + skip:
            raise RuntimeError("响应长度与文件清单不符")
        with part.open("ab") as dest:
            for chunk in response.iter_content(MIB):
                before = time.monotonic()
                count = len(chunk)
                drop = min(count, skip)
                skip -= drop
                chunk = chunk[drop:]
                if offset + len(chunk) > total:
                    raise RuntimeError("下载内容超出文件大小")
                check_space(part.parent, len(chunk), reserve)
                dest.write(chunk)
                offset += len(chunk)
                if rate:
                    time.sleep(max(0, count / rate - (time.monotonic() - before)))
        if offset != total:
            raise requests.exceptions.ChunkedEncodingError("传输提前中止")


def prepare(session, endpoint, root, plan, reserve, rate, on_link=None):
    (root / ".partial").mkdir(exist_ok=True)
    for i, (key, size, wanted, existing, part, missing) in enumerate(plan, 1):
        name = wanted[0].relative_to(root).as_posix()
        print(f"[{i}/{len(plan)}] {name} 待下载 {missing/MIB:.1f} MiB")
        if existing:
            source = existing[0]
            checked = set()
            for path in existing:
                stat = path.stat()
                inode = (stat.st_dev, stat.st_ino)
                if inode not in checked:
                    check_file(path, key, size)
                    checked.add(inode)
        else:
            if missing:
                if os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
                    raise RuntimeError(f"离线模式下缺少 {name}")
                url = f"{endpoint}/datasets/{REPO}/resolve/{REV}/{quote(name)}"
                retry(lambda: transfer(session, url, part, size, reserve, rate))
            check_file(part, key, size)
            source = part
        for path in wanted:
            if path not in existing:
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, path)  # Atomic publish, no overwrite and no second copy.
                if on_link is not None:
                    on_link(path)
        if source == part:
            part.unlink()
    print("MLVU 所选任务已全部通过校验。")


def run(args, session):
    root = Path(os.getenv("MLVU_ROOT") or SCRIPTS.parent / "assets/datasets/mlvu").resolve()
    endpoint = (os.getenv("HF_ENDPOINT") or (SCRIPTS / "hf-endpoint").read_text().strip()).rstrip("/")
    save = args.action == "fetch"
    if save:
        import fcntl
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("此目录已有 MLVU 下载任务") from None
        if endpoint == OFFICIAL:
            from huggingface_hub import get_token
            token = get_token()
            if token:
                session.headers["Authorization"] = "Bearer " + token
    rows = manifest(session, endpoint, root / f"manifest-{REV}.json", save)
    plan = list(make_plan(root, rows, args.tasks))
    total = sum(item[1] for item in plan)
    needed = sum(item[-1] for item in plan)
    reserve = args.reserve_gib * GIB
    parent = next(path for path in (root, *root.parents) if path.is_dir())
    print(f"MLVU-Dev {REV[:8]} 任务 {','.join(sorted(args.tasks))} 目标 {root}")
    print(f"文件 {sum(len(item[2]) for item in plan)} 个，去重后 {len(plan)} 个，共 {total/GIB:.2f} GiB")
    print(f"预计新增 {needed/GIB:.2f} GiB，当前可用 {shutil.disk_usage(parent).free/GIB:.2f} GiB，"
          f"预留 {args.reserve_gib} GiB")
    check_space(parent, needed, reserve)
    if save:
        prepare(session, endpoint, root, plan, reserve, args.mib_s * MIB)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "fetch"))
    parser.add_argument("tasks", type=tasks, help="batch-a | batch-b | mc | all | 2,4,5")
    parser.add_argument("--reserve-gib", type=int, default=40)
    parser.add_argument("--mib-s", type=int, default=8, help="限速，0 表示不限速")
    args = parser.parse_args()
    if min(args.reserve_gib, args.mib_s) < 0:
        parser.error("预留空间和带宽不能为负数")
    try:
        with requests.Session() as session:
            run(args, session)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        sys.exit(f"MLVU 未完成，{error}")
