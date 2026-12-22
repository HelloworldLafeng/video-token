"""Small offline checks. No Hub credentials or actual video data required."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import download as dl


def response(data, status=200, **headers):
    resp = Mock(status_code=status, headers={"Content-Length": str(len(data)), **headers})
    resp.iter_content.return_value = [data]
    session = Mock()
    session.get.return_value.__enter__ = Mock(return_value=resp)
    session.get.return_value.__exit__ = Mock(return_value=False)
    return session


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.part = self.root / "test.part"
        self.body = b"demo-video"
        self.sha = hashlib.sha256(self.body).hexdigest()
        self.rows = [(f"MLVU/video/{n}_demo/clip.mp4", len(self.body), self.sha) for n in "17"]

    def test_grouping(self):
        a, b = dl.tasks("batch-a"), dl.tasks("batch-b")
        self.assertEqual(a, dl.tasks("2,4,5"))
        self.assertEqual(a | b, dl.tasks("mc"))
        self.assertFalse(a & b)
        with self.assertRaises(dl.argparse.ArgumentTypeError):
            dl.tasks("2,10")

    def test_resume_and_ignored_range(self):
        for status in (206, 200):
            self.part.write_bytes(b"demo-")
            session = (response(b"video", 206, **{"Content-Range": "bytes 5-9/10"})
                       if status == 206 else response(self.body))
            dl.transfer(session, "url", self.part, 10, 0, 0)
            self.assertEqual(session.get.call_args.kwargs["headers"]["Range"], "bytes=5-")
            self.assertEqual(self.part.read_bytes(), self.body)

    def test_refuse_incorrect_offset(self):
        self.part.write_bytes(b"demo-")
        session = response(b"video", 206, **{"Content-Range": "bytes 4-8/10"})
        with self.assertRaises(RuntimeError):
            dl.transfer(session, "url", self.part, 10, 0, 0)
        self.assertEqual(self.part.read_bytes(), b"demo-")

    def test_verify_and_link_across_tasks(self):
        first = list(dl.make_plan(self.root, self.rows, {"1"}))
        dl.prepare(response(self.body), "url", self.root, first, 0, 0)
        second = list(dl.make_plan(self.root, self.rows, {"7"}))
        self.assertEqual(second[0][-1], 0)
        session = Mock()
        dl.prepare(session, "url", self.root, second, 0, 0)
        session.get.assert_not_called()
        self.assertTrue((self.root / self.rows[0][0]).samefile(self.root / self.rows[1][0]))
        (self.root / self.rows[0][0]).write_bytes(b"bad-content"[:10])
        with self.assertRaises(RuntimeError):
            dl.prepare(session, "url", self.root, second, 0, 0)

    def test_fail_closed_on_bad_hash(self):
        plan = list(dl.make_plan(self.root, self.rows, {"1", "7"}))
        self.assertEqual(len(plan), 1)
        with self.assertRaises(RuntimeError):
            dl.prepare(response(b"x" * 10), "url", self.root, plan, 0, 0)
        self.assertFalse((self.root / self.rows[0][0]).exists())

    def test_annotations(self):
        self.part.write_bytes(b"{}")
        key = hashlib.sha1(b"blob 2\x00{}").hexdigest()
        dl.check_file(self.part, key, 2)

    def test_reserve_and_partial_accounting(self):
        plan = list(dl.make_plan(self.root, self.rows, {"1"}))
        part = plan[0][-2]
        part.parent.mkdir()
        part.write_bytes(b"demo-")
        self.assertEqual(list(dl.make_plan(self.root, self.rows, {"1"}))[0][-1], 5)
        with patch.object(dl.shutil, "disk_usage", return_value=Mock(free=14)):
            with self.assertRaises(RuntimeError):
                dl.transfer(response(self.body), "url", part, 10, 10, 0)
        self.assertEqual(part.read_bytes(), b"demo-")

    def test_no_retry_on_gate_denial(self):
        op = Mock(side_effect=dl.requests.HTTPError(response=Mock(status_code=403)))
        with self.assertRaisesRegex(RuntimeError, "访问被拒"):
            dl.retry(op)
        op.assert_called_once()

    def test_diagnostics_hide_secrets_and_show_failed_host(self):
        req = dl.requests.Request("GET", "https://cdn.example.invalid/file?token=private").prepare()
        error = dl.requests.ConnectTimeout("private proxy", request=req)
        self.assertEqual(dl.failure_info(error), "cdn.example.invalid ConnectTimeout")
        error = dl.requests.HTTPError(response=Mock(status_code=503), request=req)
        self.assertEqual(dl.failure_info(error), "cdn.example.invalid HTTP 503")


if __name__ == "__main__":
    unittest.main()
