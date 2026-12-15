"""Synthetic downloads over loopback only. No model, server or dataset needed."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, call, patch

import requests
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from huggingface_hub._local_folder import get_local_download_paths

import prepare
import transfers

VOLUME = "src_videos.tar.partaa"
CONTENT = b"A" * transfers.MIB + b"B" * 257
SHA = hashlib.sha256(CONTENT).hexdigest()


def handler(queue, requests_seen):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            requests_seen.append((self.command, self.path, self.headers.get("Range")))
            status, headers, data = queue.pop(0) if queue else (404, {}, b"")
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        do_HEAD = respond
        do_GET = respond
    return Handler


class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queue, cls.seen = [], []
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler(cls.queue, cls.seen))
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.queue.clear()
        self.seen.clear()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.partial = get_local_download_paths(self.directory, VOLUME).incomplete_path(SHA)
        self.sleeps = Mock()
        for context in (patch.dict(os.environ, {"DOWNLOAD_MAX_RETRIES": "4", "NO_PROXY": "127.0.0.1",
                                                "no_proxy": "127.0.0.1"}),
                        patch.dict(transfers.OVO_PARTS, {VOLUME: (len(CONTENT), SHA)}),
                        patch.object(transfers.constants, "HF_HUB_OFFLINE", False),
                        patch.object(transfers.time, "sleep", self.sleeps)):
            context.start()
            self.addCleanup(context.stop)

    def download(self):
        return transfers.ovo_part(self.directory, VOLUME, self.endpoint)

    def test_hub_head_502_real_client(self):
        # 0.27.1 raises LocalEntryNotFoundError from HfHubHTTPError for a bad HEAD.
        self.queue.extend([(502, {}, b""), (200, {"X-Repo-Commit": "a"*40, "ETag": '"hash"',
                                                 "Content-Length": "3"}, b""), (200, {}, b"abc")])
        with patch.object(prepare, "HUB_ENDPOINT", self.endpoint):
            path = prepare.download("synthetic/repo", "a"*40, "test.txt", self.directory)
        self.assertEqual(path.read_bytes(), b"abc")
        self.assertEqual([m for m, _, _ in self.seen], ["HEAD", "HEAD", "GET"])
        self.sleeps.assert_called_once_with(10)

    def test_truncated_get_then_resume_and_cache(self):
        size = len(CONTENT)
        self.queue.extend([(502, {}, b""),
                           (200, {"Content-Length": str(size)}, CONTENT[:transfers.MIB]),
                           (503, {"Retry-After": "7"}, b""),
                           (206, {"Content-Range": f"bytes {transfers.MIB}-{size-1}/{size}"},
                            CONTENT[transfers.MIB:])])
        result = self.download()
        self.assertEqual(result.read_bytes(), CONTENT)
        self.assertFalse(self.partial.exists())
        self.assertEqual(result, self.download())
        self.assertEqual([m for m, _, _ in self.seen], ["GET"] * 4)
        self.assertEqual([r for _, _, r in self.seen], [None, None, "bytes=1048576-", "bytes=1048576-"])
        self.assertTrue(all(transfers.OVO_REV in url for _, url, _ in self.seen))
        self.assertEqual(self.sleeps.call_args_list, [call(10), call(20), call(7)])

    def test_restart_with_hub_partial_and_no_range_support(self):
        self.partial.write_bytes(CONTENT[:200])
        self.queue.append((200, {"Content-Length": str(len(CONTENT))}, CONTENT))
        self.assertEqual(self.download().read_bytes(), CONTENT)
        self.assertEqual(self.seen[0][-1], "bytes=200-")

    def test_retry_resolves_new_redirect_without_losing_range(self):
        size = len(CONTENT)
        self.partial.write_bytes(CONTENT[:53])
        self.queue.extend([(302, {"Location": "/cdn/first"}, b""),
                           (504, {}, b""),
                           (302, {"Location": "/cdn/second"}, b""),
                           (206, {"Content-Range": f"bytes 53-{size-1}/{size}"}, CONTENT[53:])])
        self.assertEqual(self.download().read_bytes(), CONTENT)
        self.assertEqual(self.seen[0], self.seen[2])
        self.assertEqual(self.seen[-1], ("GET", "/cdn/second", "bytes=53-"))

    def test_short_ranges_are_assembled_by_actual_size(self):
        size = len(CONTENT)
        self.queue.extend([(206, {"Content-Range": f"bytes 0-16/{size}"}, CONTENT[:17]),
                           (206, {"Content-Range": f"bytes 17-{size-1}/{size}"}, CONTENT[17:])])
        self.assertEqual(self.download().read_bytes(), CONTENT)
        self.assertEqual(self.seen[1][-1], "bytes=17-")

    def test_broken_range_preserves_offset(self):
        self.partial.write_bytes(CONTENT[:200])
        self.queue.append((206, {"Content-Range": f"bytes 0-2/{len(CONTENT)}"}, b"ABC"))
        with self.assertRaisesRegex(IOError, "unsafe Content-Range"):
            self.download()
        self.assertEqual(self.partial.read_bytes(), CONTENT[:200])
        self.assertFalse((self.directory / VOLUME).exists())

    def test_fully_received_before_interruption(self):
        self.partial.write_bytes(CONTENT)
        self.assertEqual(self.download().read_bytes(), CONTENT)
        self.assertFalse(self.seen)

    def test_hash_failure_retries_only_invalid_volume(self):
        self.queue.extend([(200, {}, b"!" + CONTENT[1:]), (200, {}, CONTENT)])
        self.assertEqual(self.download().read_bytes(), CONTENT)
        self.assertEqual([r for _, _, r in self.seen], [None, None])

    def test_repeated_corruption_is_not_published(self):
        self.queue.extend([(200, {}, CONTENT[::-1])] * 2)
        with self.assertRaisesRegex(IOError, "SHA-256 mismatch"):
            self.download()
        self.assertFalse((self.directory / VOLUME).exists())
        self.assertEqual(len(self.seen), 2)

    def test_permanent_errors_and_retry_limit(self):
        for status in (401, 403, 404):
            self.queue.append((status, {}, b""))
            with self.assertRaises(requests.HTTPError):
                self.download()
        for error in (PermissionError(), OSError(28, "No space left"), KeyboardInterrupt(),
                      requests.exceptions.SSLError("CERTIFICATE_VERIFY_FAILED")):
            with self.assertRaises(type(error)):
                transfers.retry("irrecoverable", Mock(side_effect=error))
        self.sleeps.assert_not_called()
        with self.assertRaises(requests.Timeout):
            transfers.retry("limited", Mock(side_effect=requests.Timeout()), max_retries=2)
        self.assertEqual(self.sleeps.call_args_list, [call(10), call(20)])

    def test_429_network_backoff_and_wrapped_errors(self):
        response = requests.Response()
        response.status_code = 429
        response.headers["RateLimit"] = '"api";r=0;t=19'
        error = LocalEntryNotFoundError("no cache")
        error.__cause__ = HfHubHTTPError("slow down", response=response)
        timeout = LocalEntryNotFoundError("no cache")
        timeout.__cause__ = requests.ReadTimeout()
        op = Mock(side_effect=[error, timeout, requests.ConnectionError(), ConnectionResetError(), "ok"])
        self.assertEqual(transfers.retry("test", op), "ok")
        self.assertEqual(self.sleeps.call_args_list, [call(20), call(10), call(20), call(40)])

    def test_annotation_cache_and_fallback(self):
        with patch.object(prepare, "ASSETS", self.directory), patch.object(prepare, "ANNOTATION_SHA256", SHA), \
                patch.object(prepare.requests, "get", side_effect=requests.ConnectionError()) as raw, \
                patch.object(prepare.subprocess, "run") as git, \
                patch.object(prepare.subprocess, "check_output", return_value=CONTENT):
            prepare.ovo_annotation(self.directory)
            self.assertEqual(raw.call_count, 3)
            self.assertIn("--depth=1", git.call_args.args[0])
            raw.reset_mock()
            prepare.ovo_annotation(self.directory)
            raw.assert_not_called()

    @unittest.skipUnless(shutil.which("cat"), "extraction uses server cat")
    def test_extract_restart_preserves_volumes_and_completed_videos(self):
        raw = io.BytesIO()
        names = ["a/clip.mp4", "b/clip.mp4"]
        with tarfile.open(fileobj=raw, mode="w") as archive:
            for name in names:
                member = tarfile.TarInfo("src_videos/" + name)
                member.size = len(name)
                archive.addfile(member, io.BytesIO(name.encode()))
        parts = {}
        staging = self.directory / ".archives"
        staging.mkdir()
        for name, chunk in zip(transfers.OVO_PARTS, [raw.getvalue()[i:i+2048] for i in range(0, 10240, 2048)]):
            (staging / name).write_bytes(chunk)
            parts[name] = len(chunk), hashlib.sha256(chunk).hexdigest()
        real_copy = prepare.copy_video
        def interrupt(src, target, size):
            if target.parent.name == "b":
                real_copy(io.BytesIO(b"x"), target, size)
            else:
                real_copy(src, target, size)
        with patch.dict(transfers.OVO_PARTS, parts, clear=True), \
                patch.object(prepare, "dataset_dir", return_value=self.directory), \
                patch.object(prepare, "questions", return_value=dict.fromkeys(names)), \
                patch.object(prepare, "ovo_annotation"), patch.object(transfers.requests, "get") as get:
            with patch.object(prepare, "copy_video", interrupt), self.assertRaisesRegex(IOError, "Incomplete archive"):
                prepare.prepare("ovo-bench", None)
            self.assertTrue(all((staging / name).exists() for name in parts))
            self.assertFalse((self.directory / "videos" / names[1]).exists())
            with patch.object(prepare, "copy_video", wraps=real_copy) as copy:
                prepare.prepare("ovo-bench", None)
                self.assertEqual(copy.call_count, 1)
            self.assertTrue(all(not (staging / name).exists() for name in parts))
            for name in names:
                self.assertEqual((self.directory / "videos" / name).read_text(), name)
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
