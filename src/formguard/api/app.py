"""The web app's server: page settings, the live WebSocket and the built page.

It is meant for this computer only. Requests that name another host are refused, and so are
WebSocket connections opened by other websites.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from formguard.api.config import WebConfig
from formguard.api.messages import COMMANDS, ErrorMessage, Finish, Resume, ServerMessage, Start
from formguard.api.session import BadFrame, LiveSession
from formguard.config import FormGuardConfig
from formguard.exercises import make_exercise
from formguard.keypoints import SKELETON
from formguard.pose import PoseEstimator

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
ALLOWED_HOSTS = ("127.0.0.1", "localhost")
#: WebSocket close code for a message the server cannot accept.
POLICY_VIOLATION = 1008

SessionFactory = Callable[[str, int | None], LiveSession]


def page_settings(cfg: FormGuardConfig, web: WebConfig) -> dict[str, Any]:
    """Everything the page needs to know before a set starts."""
    exercises = []
    for name, text in web.exercises.items():
        style = make_exercise(name, cfg).skeleton
        exercises.append(
            {
                "name": name,
                "title": text.title,
                "unit": text.unit,
                "camera": text.camera,
                "checks": {
                    key: {"label": check.label, "help": check.help}
                    for key, check in (
                        ("body", text.checks.body),
                        ("view", text.checks.view),
                        ("still", text.checks.still),
                    )
                },
                "faults": {label: tip.title for label, tip in text.tips.items()},
                "activeGroups": sorted(style.active),
                "faultGroups": {
                    **{label.value: sorted(groups) for label, groups in style.warnings.items()},
                    "insufficient_depth": sorted(style.depth),
                },
            }
        )
    voice = cfg.coach.voice
    return {
        "exercises": exercises,
        "goals": list(web.goals),
        "skeleton": [[int(a), int(b), group] for a, b, group in SKELETON],
        "frames": {
            "maxSide": cfg.pose.imgsz,  # more pixels than the model looks at would be wasted
            "jpegQuality": web.frames.jpeg_quality,
            "inFlight": web.frames.in_flight,
        },
        "camera": {"width": cfg.camera.width, "height": cfg.camera.height},
        "mirror": cfg.camera.mirror,
        "feedbackSeconds": cfg.ui.feedback_seconds,
        "voice": {
            "enabled": cfg.coach.enabled,
            "name": voice.voice,
            "wordsPerMinute": voice.rate_wpm,
            "maxDelaySeconds": voice.max_delay_s,
        },
    }


def same_origin(ws: WebSocket) -> bool:
    """Browsers always send the origin of the page that opens a WebSocket: it must be ours."""
    origin = ws.headers.get("origin")
    return origin is None or urlparse(origin).netloc == ws.headers.get("host")


def create_app(
    cfg: FormGuardConfig,
    web: WebConfig,
    estimator: PoseEstimator | None,
    dist: Path | None = None,
    session_factory: SessionFactory | None = None,
) -> FastAPI:
    """Build the server. ``dist`` is the built page; ``session_factory`` is replaced in tests."""
    app = FastAPI(title="FormGuard", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))
    settings = page_settings(cfg, web)
    # One thread: the pose model handles one picture at a time, whatever the number of open pages.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="formguard-pose")

    def new_session(exercise: str, goal: int | None) -> LiveSession:
        if session_factory is not None:
            return session_factory(exercise, goal)
        return LiveSession(cfg, web, estimator, exercise, goal)

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return settings

    @app.websocket("/api/live")
    async def live(ws: WebSocket) -> None:
        if not same_origin(ws):
            await ws.close(POLICY_VIOLATION)
            return
        await ws.accept()
        # A disconnect is normal: the page was closed or left the training screen.
        with contextlib.suppress(WebSocketDisconnect):
            await run_set(ws, new_session, worker, web.frames.max_bytes)

    if dist is not None:
        app.mount("/", StaticFiles(directory=dist, html=True), name="page")
    return app


async def run_set(
    ws: WebSocket, new_session: SessionFactory, worker: ThreadPoolExecutor, max_bytes: int
) -> None:
    """One connection is one set: ``start``, then pictures, until the summary is sent."""
    loop = asyncio.get_running_loop()
    session: LiveSession | None = None
    while True:
        received = await ws.receive()
        if received["type"] == "websocket.disconnect":
            return
        picture: bytes | None = received.get("bytes")
        if picture is None:
            try:
                command = COMMANDS.validate_json(received.get("text") or "")
            except ValidationError:
                await refuse(ws, "The page sent an unknown command.")
                return
            if isinstance(command, Start) and session is None:
                session = new_session(command.exercise, command.goal)
            elif isinstance(command, Resume) and session is not None:
                session.resume()
            elif isinstance(command, Finish) and session is not None:
                await send(ws, session.summary())
                return
            else:
                await refuse(ws, "The page sent a command at the wrong moment.")
                return
            continue

        if session is None or len(picture) > max_bytes:
            await refuse(ws, "The page sent a picture that cannot be used.")
            return
        try:
            message = await loop.run_in_executor(worker, session.process_jpeg, picture)
        except BadFrame as exc:
            await refuse(ws, f"The page sent a picture that cannot be used ({exc}).")
            return
        except Exception:
            log.exception("The analysis failed")
            await refuse(ws, "The analysis failed. The Terminal window shows why.")
            return
        await send(ws, message)
        if session.finished:
            await send(ws, session.summary())
            return


async def send(ws: WebSocket, message: ServerMessage) -> None:
    await ws.send_json(message)


async def refuse(ws: WebSocket, reason: str) -> None:
    error: ErrorMessage = {"type": "error", "message": reason}
    await send(ws, error)
    await ws.close(POLICY_VIOLATION)
