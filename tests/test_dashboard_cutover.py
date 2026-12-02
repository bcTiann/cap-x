"""For both dashboard modes, exercise health, links, and shared media responses."""

from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from capx.web.dashboard import DashboardHandler
from capx.web.dashboard_contract import (
    DASHBOARD_HEALTH_PATH,
    DASHBOARD_PROTOCOL,
    LEGACY_DASHBOARD_PROTOCOL,
)
from capx.web.dashboard_legacy import LegacyDashboardHandler
from capx.web.records import AttemptRecorder


@contextmanager
def server(handler, runs_dir):
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(handler, runs_dir=runs_dir)) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


class DashboardCutoverTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "runs"
        batch = self.root / "batch"
        self.attempt = batch / "episodes/seed-003/attempt-001"
        self.attempt.mkdir(parents=True)
        self.camera = b"0123456789"
        (self.attempt / "latest.jpg").write_bytes(self.camera)
        AttemptRecorder(self.attempt, "batch", "seed-003", seed=3, task="cube-stack", profile="M2", model="fixture")
        manifest = {"run_id": "batch", "episodes": [
            {"id": "seed-003", "tier": "M2", "seed": 3, "state": "complete",
             "active_attempt": "episodes/seed-003/attempt-001"},
        ]}
        (batch / "manifest.json").write_text(json.dumps(manifest))

    def test_health_distinguishes_protocols_and_canonicalizes_the_run_root(self):
        for handler, expected in (
            (DashboardHandler, DASHBOARD_PROTOCOL),
            (LegacyDashboardHandler, LEGACY_DASHBOARD_PROTOCOL),
        ):
            with self.subTest(expected=expected), server(handler, self.root / ".." / "runs") as base:
                health = base + DASHBOARD_HEALTH_PATH
                with urlopen(health, timeout=3) as response:
                    self.assertEqual(json.load(response), {"protocol": expected, "runs_dir": str(self.root.resolve())})
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                with urlopen(Request(health, method="HEAD"), timeout=3) as response:
                    self.assertGreater(int(response.headers["Content-Length"]), 0)
                    self.assertEqual(response.read(), b"")
                with self.assertRaises(HTTPError) as raised:
                    urlopen(Request(health, headers={"Host": "example.invalid"}), timeout=3)
                self.assertEqual(raised.exception.code, 403)
                raised.exception.close()

    def test_canonical_legacy_bookmark_serves_react_and_resolves_the_same_attempt(self):
        dist = self.root.parent / "dist"
        (dist / "assets").mkdir(parents=True)
        frontend = b"react dashboard"
        (dist / "preview.html").write_bytes(frontend)
        (dist / "assets/index.js").write_bytes(b"dashboard bundle")
        bookmark = "tron2:batch:seed-003"
        with patch("capx.web.dashboard.DIST", dist), server(DashboardHandler, self.root.resolve()) as base:
            for route in ("/", "/index.html"):
                with urlopen(base + route + "?run=" + bookmark, timeout=3) as response:
                    self.assertEqual(response.read(), frontend)
            with urlopen(base + "/assets/index.js", timeout=3) as response:
                self.assertEqual(response.read(), b"dashboard bundle")
            with self.assertRaises(HTTPError) as raised:
                urlopen(base + "/assets/%2e%2e/preview.html", timeout=3)
            self.assertEqual(raised.exception.code, 404)
            raised.exception.close()
            with urlopen(base + "/api/attempts", timeout=3) as response:
                rows = json.load(response)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["attemptId"], "batch:seed-003:attempt-001")
            self.assertEqual(rows[0]["legacyAliases"], [bookmark])
            with self.assertRaises(HTTPError) as raised:
                urlopen(base + "/api/runs", timeout=3)
            self.assertEqual(raised.exception.code, 404)
            raised.exception.close()
        with server(LegacyDashboardHandler, self.root.resolve()) as base:
            with urlopen(base + "?run=" + bookmark, timeout=3) as response:
                self.assertIn(b'/app.js', response.read())
            with urlopen(base + "/api/runs", timeout=3) as response:
                self.assertEqual(json.load(response)[0]["id"], bookmark)
            with self.assertRaises(HTTPError) as raised:
                urlopen(base + "/api/attempts", timeout=3)
            self.assertEqual(raised.exception.code, 404)
            raised.exception.close()

    def test_media_range_and_head_are_shared_and_read_only(self):
        paths = (
            (DashboardHandler, "/media/batch:seed-003:attempt-001/latest.jpg"),
            (LegacyDashboardHandler, "/media/tron2:batch:seed-003/latest.jpg"),
        )
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        for handler, media_path in paths:
            with self.subTest(handler=handler.__name__), server(handler, self.root.resolve()) as base:
                media = base + media_path
                with urlopen(media, timeout=3) as response:
                    self.assertEqual(response.read(), self.camera)
                    self.assertEqual(response.headers["Accept-Ranges"], "bytes")
                for requested, expected_range, content in (
                    ("bytes=3-5", "bytes 3-5/10", b"345"),
                    ("bytes=-3", "bytes 7-9/10", b"789"),
                    ("bytes=8-", "bytes 8-9/10", b"89"),
                ):
                    headers = {"Range": requested}
                    with urlopen(Request(media, headers=headers), timeout=3) as response:
                        self.assertEqual((response.status, response.read()), (206, content))
                        self.assertEqual(response.headers["Content-Range"], expected_range)
                    with urlopen(Request(media, method="HEAD", headers=headers), timeout=3) as response:
                        self.assertEqual((response.status, response.read()), (206, b""))
                        self.assertEqual(int(response.headers["Content-Length"]), len(content))
                for invalid in ("bytes=10-", "bytes=5-1", "bytes=-0", "bytes=0-1,8-9", "bytes=-"):
                    with self.assertRaises(HTTPError) as raised:
                        urlopen(Request(media, headers={"Range": invalid}), timeout=3)
                    self.assertEqual(raised.exception.code, 416)
                    self.assertEqual(raised.exception.headers["Content-Range"], "bytes */10")
                    raised.exception.close()
        after = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(after, before)
