"""Shared loopback HTTP and media responses for dashboard readers."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import urlsplit

from capx.web.dashboard_contract import DASHBOARD_HEALTH_PATH, dashboard_identity


class DashboardHTTPHandler(BaseHTTPRequestHandler):
    """Serve local dashboard data without writing to the experiment store."""

    legacy = False

    def __init__(self, *args, runs_dir: Path, evaluation_dir: Path | None = None, **kwargs):
        self.runs_dir = runs_dir
        self.evaluation_dir = evaluation_dir
        super().__init__(*args, **kwargs)

    def do_GET(self):
        self._dispatch_read(include_body=True)

    def do_HEAD(self):
        self._dispatch_read(include_body=False)

    def _dispatch_read(self, include_body):
        port = self.server.server_port
        if self.headers.get("Host", "").lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.send_error(403)
            return
        try:
            if urlsplit(self.path).path == DASHBOARD_HEALTH_PATH:
                self.send_json(dashboard_identity(self.runs_dir, legacy=self.legacy), include_body)
            else:
                self.handle_get(include_body)
        except (FileNotFoundError, KeyError):
            self.send_error(404)
        except (ValueError, OverflowError):
            self.send_error(400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, data, include_body):
        data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if include_body:
            self.wfile.write(data)

    def send_file(self, path: Path, include_body: bool):
        with path.open("rb") as source:
            source.seek(0, 2)
            size = source.tell()
            start, stop = 0, size - 1
            requested_range = self.headers.get("Range")
            if requested_range:
                match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", requested_range)
                first, last = match.groups() if match else ("", "")
                try:
                    if first:
                        start = int(first)
                        if last:
                            stop = min(stop, int(last))
                    elif last:
                        start = max(0, size - int(last))
                except ValueError:
                    start = size
                if not (first or last) or start > stop:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            self.send_response(206 if requested_range else 200)
            content_type = "text/plain; charset=utf-8" if path.suffix == ".log" else mimetypes.guess_type(path)[0]
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Accept-Ranges", "bytes")
            remaining = stop - start + 1
            self.send_header("Content-Length", str(remaining))
            if requested_range:
                self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
            self.end_headers()
            if include_body:
                source.seek(start)
                while remaining and (block := source.read(min(remaining, 65536))):
                    self.wfile.write(block)
                    remaining -= len(block)

    def log_message(self, *_):
        return
