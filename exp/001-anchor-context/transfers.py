"""Retry transient Hub errors and safely resume the five pinned OVO source volumes."""
import hashlib
import os
from pathlib import Path
import re
import time
from email.utils import parsedate_to_datetime

import requests
from huggingface_hub import constants, hf_hub_url
from huggingface_hub._local_folder import get_local_download_paths
from huggingface_hub.errors import FileMetadataError

from data import OVO_REV

# LFS sizes and SHA-256 from /api/datasets/JoeLeelyf/OVO-Bench/tree/<OVO_REV>.
# This lets a partial transfer continue without another HEAD or API listing.
OVO_PARTS = {
    "src_videos.tar.partaa": (10737418240, "440388e5bb67d169f54d1298a189128aa1ade29b874de8279a680a8494cbb4c0"),
    "src_videos.tar.partab": (10737418240, "d545ff026a1b4dffa2a197f24b8ad451268e74596c09100dd806215e58188703"),
    "src_videos.tar.partac": (10737418240, "f5e3b5d21d3f68d146c0ac89c0cedb06a8aa2f150eb2e285331e17dc1e695142"),
    "src_videos.tar.partad": (10737418240, "3a38ead4ccf2eed7ba37abdee01ca19b51891dea07c049366663e8c3546ea1fc"),
    "src_videos.tar.partae": (3392071680, "ede5cbcc4f4099eb42c4df5f316799c01ccb9f1cb07e347017e1eb354e6e5d6b"),
}
MIB = 1024 * 1024


def cooldown(headers, fallback):
    value = headers.get("Retry-After", "").strip()
    if value.isdigit():
        return max(1, int(value))
    if value:
        try:
            return max(1, int(parsedate_to_datetime(value).timestamp() - time.time()) + 1)
        except (ValueError, TypeError, OverflowError):
            pass
    reset = re.search(r"(?:^|;)\s*t=(\d+)\b", headers.get("RateLimit", ""))
    return int(reset[1]) + 1 if reset else fallback


def retry_reason(error):
    """Hub 0.27 wraps HEAD failures inside LocalEntryNotFoundError."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        response = getattr(error, "response", None)
        if response is not None:
            status = response.status_code
            if status in (408, 429) or 500 <= status < 600:
                return f"HTTP {status}", response.headers
            return None
        if isinstance(error, requests.exceptions.SSLError) and "CERTIFICATE_VERIFY_FAILED" in str(error):
            return None
        if isinstance(error, (requests.ConnectionError, requests.Timeout,
                              requests.exceptions.ChunkedEncodingError,
                              ConnectionError, TimeoutError, FileMetadataError)):
            return type(error).__name__, {}
        error = error.__cause__ or error.__context__
    return None


def retry(name, operation, *, max_retries=None):
    if max_retries is None:
        max_retries = int(os.environ.get("DOWNLOAD_MAX_RETRIES", "-1"))
    if max_retries < -1:
        raise ValueError("DOWNLOAD_MAX_RETRIES must be -1 or nonnegative")
    attempts, delay, throttle = 0, 10, 300
    while True:
        try:
            return operation()
        except Exception as exc:
            failure = retry_reason(exc)
            if failure is None or attempts == max_retries:
                raise
            reason, headers = failure
        attempts += 1
        if reason == "HTTP 429":
            seconds = cooldown(headers, throttle)
            throttle = min(1800, throttle * 2)
        else:
            seconds = cooldown(headers, delay)
            delay = min(300, delay * 2)
        print(f"{name}: {reason}, retry #{attempts} in {seconds}s", flush=True)
        time.sleep(seconds)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def transfer(url, partial, name, total):
    """Resume from disk. Resolve the pinned URL afresh for each new request."""
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == total:
        return
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(f"{name}: missing volume while HF_HUB_OFFLINE is enabled")
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    print(f"{name}: GET from {offset}/{total} bytes", flush=True)
    with requests.get(url, stream=True, headers=headers, timeout=(30, 90)) as response:
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise IOError(f"{name}: unexpected content encoding; partial file preserved")
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise IOError(f"{name}: missing or malformed Content-Range")
            start, end, size = map(int, match.groups())
            if start != offset or size != total or not start <= end < total:
                raise IOError(f"{name}: unsafe Content-Range {match[0]} for offset {offset}")
        elif response.status_code == 200 and "Content-Range" not in response.headers:
            start, end = 0, total - 1
        else:
            raise IOError(f"{name}: unexpected HTTP response {response.status_code}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != end - start + 1:
            raise IOError(f"{name}: unexpected Content-Length {length}; partial file preserved")
        if response.headers.get("Content-Type", "").lower().startswith(("text/", "application/json")):
            raise IOError(f"{name}: received a text response instead of an archive")
        skip = offset - start
        if skip:
            # Some proxies ignore Range. Keep the existing prefix even if this GET fails.
            print(f"{name}: Range ignored, skipping {skip} bytes of full response", flush=True)
        count = offset
        last_log = time.monotonic()
        with partial.open("ab") as dst:
            for chunk in response.iter_content(chunk_size=MIB):
                if skip:
                    drop = min(skip, len(chunk))
                    skip -= drop
                    chunk = chunk[drop:]
                if count + len(chunk) > end + 1:
                    raise IOError(f"{name}: response exceeds declared range")
                dst.write(chunk)
                count += len(chunk)
                if time.monotonic() - last_log >= 60:
                    print(f"{name}: {count}/{total} bytes ({count/total:.1%})", flush=True)
                    last_log = time.monotonic()
        if count != end + 1:
            raise requests.exceptions.ChunkedEncodingError(f"{name}: response stopped at {count}")


def ovo_part(directory: Path, name: str, endpoint: str):
    """Never publish an unverified part. Reuse 0.27.1's local_dir .incomplete file."""
    total, expected = OVO_PARTS[name]
    paths = get_local_download_paths(directory, name)
    target = paths.file_path
    partial = paths.incomplete_path(expected)
    if target.is_file() and target.stat().st_size == total and sha256(target) == expected:
        print(f"{name}: verified cached volume", flush=True)
        return target
    url = hf_hub_url("JoeLeelyf/OVO-Bench", name, repo_type="dataset",
                     revision=OVO_REV, endpoint=endpoint)
    for attempt in range(2):
        while not partial.exists() or partial.stat().st_size < total:
            retry(name, lambda: transfer(url, partial, name, total))
        print(f"{name}: checking SHA-256", flush=True)
        if partial.stat().st_size == total and sha256(partial) == expected:
            os.replace(partial, target)
            print(f"{name}: verified {total} bytes", flush=True)
            return target
        # Only discard a provably corrupt cache entry, never a short transfer.
        partial.unlink()
        if attempt:
            raise IOError(f"{name}: repeated size or SHA-256 mismatch, refusing to extract")
        print(f"{name}: corrupt cached bytes, downloading this volume again", flush=True)
