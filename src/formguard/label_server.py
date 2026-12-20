"""The labelling page's small web server (standard library only).

It listens on this computer only (127.0.0.1): the videos are never sent anywhere else. The page
gets rep numbers and pictures, not file names, because those contain the dataset's good/bad label.
"""

from __future__ import annotations

import base64
import functools
import json
import logging
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from formguard.data.config import LabellingConfig
from formguard.labelling import CHOICES, LabelRep, LabelStore, read_clip

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
MAX_BODY = 10_000  # bytes; a label is far smaller
CACHED_CLIPS = 12  # the page loads a few reps ahead


class LabelServer(ThreadingHTTPServer):
    """Serves the page for one person's labels."""

    daemon_threads = True

    def __init__(
        self,
        port: int,
        reps: Sequence[LabelRep],
        store: LabelStore,
        raw_dir: Path,
        cfg: LabellingConfig,
    ) -> None:
        super().__init__((HOST, port), _Handler)
        self.store = store
        self._reps = {rep.rep_id: rep for rep in reps}
        self._page = resources.files("formguard").joinpath("label_page.html").read_bytes()

        @functools.lru_cache(maxsize=CACHED_CLIPS)
        def clip(rep_id: str) -> bytes:
            rep = self._reps[rep_id]
            frames = [base64.b64encode(f).decode("ascii") for f in read_clip(raw_dir, rep, cfg)]
            return json.dumps({"fps": rep.fps, "frames": frames}).encode("utf-8")

        self._clip = clip

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_address[1]}/"

    def page(self) -> bytes:
        return self._page

    def session(self) -> dict[str, Any]:
        labels = self.store.labels
        return {
            "choices": [
                {"key": c.key, "value": c.value, "title": c.title, "hint": c.hint, "alone": c.alone}
                for c in CHOICES
            ],
            "reps": [{"id": r, "labels": labels.get(r, [])} for r in self._reps],
        }

    def clip(self, rep_id: str) -> bytes:
        """The rep's pictures as JSON; KeyError if there is no such rep."""
        return self._clip(rep_id)

    def save(self, rep_id: str, values: list[str]) -> tuple[str, ...]:
        if rep_id not in self._reps:
            raise ValueError(f"unknown rep {rep_id!r}")
        return self.store.set(rep_id, values)


class _Handler(BaseHTTPRequestHandler):
    server: LabelServer

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self._send(HTTPStatus.OK, self.server.page(), "text/html; charset=utf-8")
        elif url.path == "/api/session":
            self._send_json(HTTPStatus.OK, self.server.session())
        elif url.path == "/api/clip":
            rep_id = parse_qs(url.query).get("rep", [""])[0]
            try:
                self._send(HTTPStatus.OK, self.server.clip(rep_id), "application/json")
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "This rep does not exist."})
            except RuntimeError as exc:
                log.error("%s", exc)
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "The video file could not be read. See the Terminal window."},
                )
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/label":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        # Other websites open in the same browser cannot send JSON here without asking first
        # (and are then refused), so they cannot change any labels.
        if self.headers.get_content_type() != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "JSON only"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("bad request size")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or not isinstance(body.get("labels"), list):
                raise ValueError("expected {rep, labels}")
            saved = self.server.save(str(body.get("rep")), [str(v) for v in body["labels"]])
        except ValueError as exc:  # includes malformed JSON
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except OSError as exc:
            log.error("Could not save the label: %s", exc)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "The label could not be saved."}
            )
            return
        self._send_json(HTTPStatus.OK, {"labels": saved})

    def _send_json(self, status: HTTPStatus, data: object) -> None:
        self._send(status, json.dumps(data).encode("utf-8"), "application/json")

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page moved on before the pictures arrived

    def log_message(self, format: str, *args: Any) -> None:
        log.debug(format, *args)
