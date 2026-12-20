from __future__ import annotations

import base64
import dataclasses
import http.client
import json
import math
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from formguard.data.config import LabellingConfig, load_datasets_config
from formguard.data.pushup_segment import cut_pushups, shoulder_height
from formguard.data.sources import mendeley
from formguard.keypoints import KP
from formguard.label_server import LabelServer
from formguard.labelling import (
    LabelRep,
    LabelStore,
    check_labels,
    cohen_kappa,
    labels_path,
    load_rep_list,
    read_clip,
    save_rep_list,
    summary,
)

FPS = 15.0
BODY = 400.0  # shoulder-ankle distance in pixels


@pytest.fixture(scope="module")
def cfg() -> LabellingConfig:
    return load_datasets_config().labelling


def heights(drops: list[float], top: float = 0.4, period_s: float = 2.0) -> np.ndarray:
    """Shoulder height with one rep per entry, each going down by that many body lengths."""
    n = int(period_s * FPS)
    wave = (1 - np.cos(2 * np.pi * np.arange(n) / n)) / 2
    return np.concatenate([[top], *(top - d * wave for d in drops), [top]])


def pushup_keypoints(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Side-on body whose shoulders are ``height`` body lengths above the hands."""
    kp = np.full((len(height), 17, 2), np.nan)
    hands = 500.0
    y = hands - height * BODY
    for joints, x, py in (
        ((KP.L_SHOULDER, KP.R_SHOULDER), 200.0, y),
        ((KP.L_WRIST, KP.R_WRIST), 200.0, np.full(len(y), hands)),
        ((KP.L_HIP, KP.R_HIP), 400.0, (y + hands) / 2),
        ((KP.L_ANKLE, KP.R_ANKLE), 600.0, np.full(len(y), hands)),
    ):
        for j in joints:
            kp[:, j, 0], kp[:, j, 1] = x, py
    return kp, np.where(np.isfinite(kp[..., 0]), 0.9, 0.0)


# --------------------------------------------------------------------------- cutting


def test_deep_and_very_shallow_reps_are_both_cut(cfg: LabellingConfig) -> None:
    h = heights([0.25, 0.06, 0.25, 0.06])
    spans = cut_pushups(h, FPS, cfg.cut)
    assert len(spans) == 4
    for n, span in enumerate(spans):
        bottom = 1 + (n + 0.5) * 2 * FPS
        assert span.start < bottom < span.end


def test_jitter_and_resting_are_not_reps(cfg: LabellingConfig) -> None:
    noise = np.random.default_rng(0).normal(0.0, 0.004, 200)
    assert cut_pushups(0.4 + noise, FPS, cfg.cut) == []


def test_rest_at_the_top_is_left_out(cfg: LabellingConfig) -> None:
    h = np.concatenate([np.full(60, 0.4), heights([0.25]), np.full(60, 0.4)])
    (span,) = cut_pushups(h, FPS, cfg.cut)
    assert span.start >= 60 and span.end <= 60 + 32


def test_half_filmed_rep_is_dropped(cfg: LabellingConfig) -> None:
    h = heights([0.25, 0.25])
    assert len(cut_pushups(h, FPS, cfg.cut)) == 2
    assert len(cut_pushups(h[:-12], FPS, cfg.cut)) == 1  # stops soon after the second bottom


def test_short_gaps_are_bridged_and_long_gaps_are_not(cfg: LabellingConfig) -> None:
    short, long = heights([0.25, 0.25]), heights([0.25, 0.25])
    short[14:18] = np.nan
    long[5:27] = np.nan
    assert len(cut_pushups(short, FPS, cfg.cut)) == 2
    assert len(cut_pushups(long, FPS, cfg.cut)) == 1


def test_shoulder_height_is_in_body_lengths_and_needs_the_position(cfg: LabellingConfig) -> None:
    h = np.full(40, 0.4)
    kp, conf = pushup_keypoints(h)
    body = math.hypot(400.0, 0.4 * BODY)
    out = shoulder_height(kp, conf, FPS, 0.5, 50.0, cfg.cut)
    np.testing.assert_allclose(out, 0.4 * BODY / body)

    kp[10:20, [KP.L_HIP, KP.R_HIP]] = [200.0, 600.0]  # upright trunk: kneeling or standing
    conf[25:30, [KP.L_SHOULDER, KP.R_SHOULDER]] = 0.1  # hidden shoulders
    out = shoulder_height(kp, conf, FPS, 0.5, 50.0, cfg.cut)
    assert np.isnan(out[10:20]).all() and np.isnan(out[25:30]).all()
    assert np.isfinite(out[:10]).all() and np.isfinite(out[30:]).all()


# --------------------------------------------------------------------------- dataset copies


def test_copies_are_skipped_or_marked(tmp_path: Path) -> None:
    source = dataclasses.replace(
        load_datasets_config().mendeley,
        exercise_keyword="push_up",
        misfiled=("subject_013_push_up_good_side",),
    )
    for name, content in {
        "subject_010_push_up_good_side": b"same",
        "subject_013_push_up_good_side": b"same",  # listed as misfiled
        "subject_019_push_up_good_side": b"both",
        "subject_019_push_up_bad_side": b"both",  # one video, two labels
        "subject_020_push_up_bad_side": b"else",  # same size, other content
    }.items():
        (tmp_path / f"{name}.mp4").write_bytes(content)
    videos, report = mendeley.discover(tmp_path, source)
    assert [(v.subject, v.quality) for v in videos] == [
        ("s10", "good"),
        ("s19", "unknown"),
        ("s20", "bad"),
    ]
    assert report.problems == []


def test_unlisted_copy_under_another_person_is_reported(tmp_path: Path) -> None:
    source = dataclasses.replace(load_datasets_config().mendeley, misfiled=())
    for person in ("001", "002"):
        (tmp_path / f"subject_{person}_squat_good_side.mp4").write_bytes(b"same")
    videos, report = mendeley.discover(tmp_path, source)
    assert len(videos) == 1 and "several people" in report.problems[0]


# --------------------------------------------------------------------------- labels


def test_check_labels() -> None:
    assert check_labels(["hip_pike", "insufficient_depth"]) == ("insufficient_depth", "hip_pike")
    for wrong in ([], ["nonsense"], ["correct", "hip_sag"], ["unclear", "correct"]):
        with pytest.raises(ValueError):
            check_labels(wrong)


def test_store_saves_every_answer_and_continues(tmp_path: Path) -> None:
    path = labels_path(tmp_path / "new", "a")
    store = LabelStore(path)
    store.set("r002", ["hip_sag", "insufficient_depth"])
    store.set("r001", ["hip_pike"])
    store.set("r001", ["correct"])  # changed their mind
    assert path.read_text() == "rep_id,labels\nr001,correct\nr002,insufficient_depth|hip_sag\n"
    assert LabelStore(path).labels == store.labels
    assert list(path.parent.iterdir()) == [path]  # no temporary file left behind


def test_failed_save_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = LabelStore(labels_path(tmp_path, "a"))
    store.set("r001", ["correct"])

    def disk_full(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("formguard.labelling.os.replace", disk_full)
    with pytest.raises(OSError):
        store.set("r002", ["correct"])
    assert store.labels == LabelStore(store.path).labels == {"r001": ("correct",)}


@pytest.mark.parametrize("name", ["", "../x", "A b", "x" * 21])
def test_names_cannot_escape_the_folder(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        labels_path(tmp_path, name)


def rep(n: int, source: str = "v.avi", start: int = 10, end: int = 20) -> LabelRep:
    return LabelRep(f"r{n:03d}", source, f"s{n:02d}", start, end, FPS, 20, 10, 120, 70)


def test_rep_list_round_trip(tmp_path: Path) -> None:
    reps = [rep(1), rep(2, "Dataset, x/good/v.mp4")]
    save_rep_list(tmp_path / "reps.csv", reps)
    assert load_rep_list(tmp_path / "reps.csv") == reps


def test_kappa_and_summary() -> None:
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert math.isnan(cohen_kappa([True, True], [True, True]))
    good, sag = ("correct",), ("hip_sag",)
    text = summary(
        [rep(n) for n in range(1, 5)],
        {
            "a": {"r001": good, "r002": sag, "r003": ("unclear",), "r004": good},
            "b": {"r001": good, "r002": good, "r003": good},
        },
    )
    assert "a: 4 of 4 reps labelled" in text
    assert "a and b: 3 reps in common, 2 clear to both" in text
    assert "exactly the same answer: 50%" in text


# --------------------------------------------------------------------------- video and server


def write_video(path: Path, frames: int = 40) -> None:
    """Frame n is filled with grey level 5 * n, so a frame can be recognised."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (160, 80))
    for n in range(frames):
        out.write(np.full((80, 160, 3), 5 * n, np.uint8))
    out.release()


def grey(jpeg: bytes) -> tuple[float, tuple[int, ...]]:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return float(image.mean()) / 5, image.shape


def test_clip_shows_the_right_frames_and_area(tmp_path: Path, cfg: LabellingConfig) -> None:
    write_video(tmp_path / "v.avi")
    pad = round(cfg.clip_pad_s * FPS)
    clip = read_clip(tmp_path, rep(1), cfg)
    assert len(clip) == 11 + 2 * pad
    first, shape = grey(clip[0])
    assert first == pytest.approx(10 - pad, abs=0.5) and shape == (60, 100, 3)
    assert grey(clip[-1])[0] == pytest.approx(20 + pad, abs=0.5)
    # at the very end of the video there is less to show, which is not an error
    assert len(read_clip(tmp_path, rep(1, start=30, end=39), cfg)) == 10 + pad
    with pytest.raises(RuntimeError):
        read_clip(tmp_path, rep(1, source="missing.avi"), cfg)


@pytest.fixture
def server(tmp_path: Path, cfg: LabellingConfig) -> Iterator[LabelServer]:
    write_video(tmp_path / "subject_001_good.avi")
    reps = [rep(1, "subject_001_good.avi"), rep(2, "missing.avi")]
    srv = LabelServer(0, reps, LabelStore(tmp_path / "labels_a.csv"), tmp_path, cfg)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def call(
    srv: LabelServer, method: str, path: str, body: Any = None, kind: str = "application/json"
) -> tuple[int, Any]:
    connection = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    data = None if body is None else (body if isinstance(body, str) else json.dumps(body))
    connection.request(method, path, data, {"Content-Type": kind})
    reply = connection.getresponse()
    text = reply.read().decode()
    connection.close()
    is_json = "json" in (reply.getheader("Content-Type") or "")
    return reply.status, json.loads(text) if is_json else text


def test_server_labels_a_rep(server: LabelServer) -> None:
    status, page = call(server, "GET", "/")
    assert status == 200 and "<title>Label push-ups</title>" in page
    status, saved = call(
        server, "POST", "/api/label", {"rep": "r001", "labels": ["hip_pike", "insufficient_depth"]}
    )
    assert (status, saved) == (200, {"labels": ["insufficient_depth", "hip_pike"]})
    _, session = call(server, "GET", "/api/session")
    assert session["reps"][0] == {"id": "r001", "labels": ["insufficient_depth", "hip_pike"]}
    status, clip = call(server, "GET", "/api/clip?rep=r001")
    assert status == 200 and grey(base64.b64decode(clip["frames"][0]))[1] == (60, 100, 3)


def test_server_never_reveals_the_datasets_own_label(server: LabelServer) -> None:
    _, session = call(server, "GET", "/api/session")
    _, clip = call(server, "GET", "/api/clip?rep=r001")
    assert set(session["reps"][0]) == {"id", "labels"} and set(clip) == {"fps", "frames"}
    _, error = call(server, "GET", "/api/clip?rep=r002")
    for text in (json.dumps(session), json.dumps(error)):
        assert "good" not in text and "subject_" not in text and "missing.avi" not in text


def test_server_refuses_bad_requests(server: LabelServer) -> None:
    ok = {"rep": "r001", "labels": ["correct"]}
    assert call(server, "POST", "/api/label", ok, kind="text/plain")[0] == 415
    for wrong in ("{", "[]", {"rep": "r001"}, {**ok, "rep": "r999"}, {**ok, "labels": ["x"]}):
        assert call(server, "POST", "/api/label", wrong)[0] == 400
    assert call(server, "POST", "/api/other", ok)[0] == 404
    assert call(server, "GET", "/api/clip?rep=r999")[0] == 404
    assert call(server, "GET", "/api/clip?rep=r002")[0] == 500
    assert server.store.labels == {}
    assert server.server_address[0] == "127.0.0.1"
