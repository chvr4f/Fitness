"""The web app's server, with synthetic poses in place of the camera and the pose model."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from synth import PushupSpec, SquatSpec, default_conf, detection, pose_at, pushup_at, pushup_session

from formguard.api.app import create_app
from formguard.api.config import WebConfig, load_web_config
from formguard.api.session import TIME_HEADER, BadFrame, LiveSession, decode_frame
from formguard.config import ConfigError, FormGuardConfig
from formguard.pose import Detection

WIDTH, HEIGHT = 1280, 720
LIVE = "ws://localhost/api/live"
PAGE_START = 1000.0  # the page's clock does not start at 0
Stream = list[tuple[float, list[Detection]]]


@pytest.fixture(scope="module")
def web(cfg: FormGuardConfig) -> WebConfig:
    return load_web_config(cfg)


def jpeg(t: float = 0.0) -> bytes:
    ok, data = cv2.imencode(".jpg", np.zeros((36, 64, 3), dtype=np.uint8))
    assert ok
    return TIME_HEADER.pack(t) + data.tobytes()


def play(session: LiveSession, stream: Stream, start: float = PAGE_START) -> list[Any]:
    """Feed a stream until the session says the set is over."""
    messages = []
    for t, detections in stream:
        messages.append(session.process_detections(detections, start + t, WIDTH, HEIGHT))
        if session.finished:
            break
    return messages


def hold_top(seconds: float, after: Stream) -> Stream:
    top = [detection(pushup_at(PushupSpec(), 0.0), default_conf("side"))]
    start = after[-1][0] + 1 / 30
    return [(start + i / 30, top) for i in range(int(seconds * 30))]


def test_a_set_from_get_ready_to_summary(cfg: FormGuardConfig, web: WebConfig) -> None:
    session = LiveSession(cfg, web, None, "pushup")
    shallow = PushupSpec(bottom_elbow_deg=125.0)
    stream = pushup_session(shallow, reps=3)
    messages = play(session, stream + hold_top(20, after=stream))
    json.dumps(messages, allow_nan=False)  # plain JSON, no NaN

    first, last = messages[0], messages[-1]
    assert not first["ready"] and first["checks"]["body"] and not first["checks"]["still"]
    assert last["ready"] and last["checks"] == {"body": True, "view": True, "still": True}
    assert [m["count"] for m in messages if m["rep"]] == [1, 2, 3]
    assert all(m["rep"]["faults"] == ["insufficient_depth"] for m in messages if m["rep"])
    deepest = max(m["depth"] for m in messages if m["depth"] is not None)
    assert 0.3 < deepest < 1.0  # the gauge stays above the target line
    assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in first["keypoints"])

    # The athlete stops: the set ends by itself, and the summary is spoken once.
    assert session.finished and len(messages) < len(stream) + 10 * 30
    assert "summary" not in {c["kind"] for m in messages for c in m["cues"]}
    summary = session.summary()
    assert summary["spoken"] == "Set done. 3 reps, average score {}.".format(summary["average"])
    assert summary["mistake"] is not None and summary["mistake"]["count"] == 3
    assert summary["mistake"]["title"] == web.exercises["pushup"].tips["insufficient_depth"].title


def test_goal_ends_the_set_after_a_short_rest(cfg: FormGuardConfig, web: WebConfig) -> None:
    session = LiveSession(cfg, web, None, "pushup", goal=2)
    stream = pushup_session(PushupSpec(), reps=2)
    messages = play(session, stream + hold_top(6, after=stream))
    assert session.finished
    times = [t for t, _ in stream + hold_top(6, after=stream)]
    last_rep = max(i for i, m in enumerate(messages) if m["rep"])
    rest = times[len(messages) - 1] - times[last_rep]
    assert rest == pytest.approx(web.finish_delay_s, abs=0.1)
    spoken = [c["text"] for m in messages for c in m["cues"] if c["kind"] == "rep"]
    assert spoken[-1] == f"2. {cfg.coach.phrases.goal_reached}"
    assert session.summary()["mistake"] is None


def test_a_pause_neither_counts_nor_ends_the_set(cfg: FormGuardConfig, web: WebConfig) -> None:
    session = LiveSession(cfg, web, None, "pushup")
    first = pushup_session(PushupSpec(), reps=2)
    play(session, first)
    session.resume()
    again = play(session, pushup_session(PushupSpec(), reps=1), start=PAGE_START + 300.0)
    assert not session.finished  # the five minutes in between are not a rest
    assert again[0]["ready"] and again[-1]["count"] == 3


def test_the_coach_is_not_ready_for_someone_standing(cfg: FormGuardConfig, web: WebConfig) -> None:
    session = LiveSession(cfg, web, None, "pushup")
    standing = [detection(pose_at(SquatSpec(), 0.0), default_conf("side"))]
    messages = play(session, [(i / 30, standing) for i in range(60)])
    assert messages[-1]["checks"] == {"body": True, "view": True, "still": False}
    facing = [detection(pose_at(SquatSpec(view="front"), 0.0), default_conf("front"))]
    messages = play(LiveSession(cfg, web, None, "pushup"), [(i / 30, facing) for i in range(60)])
    assert messages[-1]["checks"] == {"body": True, "view": False, "still": False}
    nobody = play(LiveSession(cfg, web, None, "squat"), [(0.0, [])])[0]
    assert nobody["keypoints"] is None and not nobody["person"] and nobody["depth"] is None


def test_summary_without_reps(cfg: FormGuardConfig, web: WebConfig) -> None:
    summary = LiveSession(cfg, web, None, "squat", goal=10).summary()
    assert summary["reps"] == [] and summary["average"] is None and summary["spoken"] is None


def test_decode_frame() -> None:
    t, image = decode_frame(jpeg(12.5))
    assert t == 12.5 and image.shape == (36, 64, 3)
    for bad in (b"", b"1234", TIME_HEADER.pack(1.0) + b"not a jpeg", jpeg(float("nan"))):
        with pytest.raises(BadFrame):
            decode_frame(bad)


def test_web_config_needs_a_tip_for_every_fault(cfg: FormGuardConfig, web: WebConfig) -> None:
    for name, text in web.exercises.items():
        assert text.checks.body.label and text.tips, name
    with pytest.raises(ConfigError, match="goals"):
        dataclasses.replace(web, goals=(10, 5))
    with pytest.raises(ConfigError, match="exercises"):
        dataclasses.replace(web, exercises={"squat": web.exercises["squat"]})


# --------------------------------------------------------------------------- over the network


class FakeEstimator:
    """Stands in for the pose model: the picture is ignored, the poses come from a list."""

    def __init__(self) -> None:
        self.poses: Iterator[list[Detection]] = iter(())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return next(self.poses, [])


@pytest.fixture()
def estimator() -> FakeEstimator:
    return FakeEstimator()


@pytest.fixture()
def client(cfg: FormGuardConfig, web: WebConfig, estimator: FakeEstimator) -> Iterator[TestClient]:
    app = create_app(cfg, web, estimator)  # type: ignore[arg-type]
    with TestClient(app, base_url="http://localhost") as c:
        yield c


def test_settings(client: TestClient, cfg: FormGuardConfig) -> None:
    settings = client.get("/api/settings").json()
    assert {e["name"] for e in settings["exercises"]} == {"squat", "pushup"}
    assert settings["frames"]["maxSide"] == cfg.pose.imgsz
    for exercise in settings["exercises"]:
        assert set(exercise["faultGroups"]) <= set(exercise["faults"])
    assert client.get("/api/settings", headers={"host": "evil.example"}).status_code == 400


def test_live_set_over_the_websocket(client: TestClient, estimator: FakeEstimator) -> None:
    stream = pushup_session(PushupSpec(), reps=2)
    estimator.poses = iter([d for _, d in stream])
    with client.websocket_connect(LIVE, headers={"origin": "http://localhost"}) as ws:
        ws.send_json({"type": "start", "exercise": "pushup", "goal": None})
        for t, _ in stream:
            ws.send_bytes(jpeg(t))
            message = ws.receive_json()
            assert message["type"] == "frame"
        assert message["count"] == 2
        ws.send_json({"type": "finish"})
        summary = ws.receive_json()
        assert summary["type"] == "summary" and len(summary["reps"]) == 2


@pytest.mark.parametrize(
    "messages",
    [
        [{"type": "finish"}],  # before start
        [{"type": "start", "exercise": "yoga"}],
        [{"type": "start", "exercise": "squat", "goal": 0}],
        [{"type": "start", "exercise": "squat"}, {"type": "start", "exercise": "squat"}],
        ["not json"],
        [jpeg()],  # a picture before start
        [{"type": "start", "exercise": "squat"}, TIME_HEADER.pack(0.0) + b"not a jpeg"],
        [{"type": "start", "exercise": "squat"}, b"0" * 3_000_000],
    ],
)
def test_bad_messages_end_the_connection(client: TestClient, messages: list[Any]) -> None:
    with client.websocket_connect(LIVE) as ws:
        for message in messages:
            if isinstance(message, bytes):
                ws.send_bytes(message)
            elif isinstance(message, str):
                ws.send_text(message)
            else:
                ws.send_json(message)
        assert ws.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_other_websites_cannot_connect(client: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(LIVE, headers={"origin": "https://evil.example"}),
    ):
        pass
