from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from synth import (
    PushupSpec,
    SquatSpec,
    default_conf,
    detection,
    pose_at,
    pushup_at,
    pushup_session,
    squat_session,
)

from formguard.config import FormGuardConfig
from formguard.exercises import PushupExercise
from formguard.features import View
from formguard.keypoints import KP
from formguard.overlay import Overlay
from formguard.pipeline import FormGuardPipeline
from formguard.pushup import PushupFeatureExtractor, hip_bend_deg
from formguard.reps import Phase
from formguard.rules import CheckStatus, FormLabel
from formguard.session import CsvRepLogger, RepResult, csv_fields


def run(cfg: FormGuardConfig, stream, view_mode: str = "auto") -> FormGuardPipeline:
    pipeline = FormGuardPipeline(cfg, exercise="pushup")
    pipeline.set_view_mode(view_mode)
    for t, detections in stream:
        pipeline.process_detections(detections, t)
    return pipeline


def assess(cfg: FormGuardConfig, spec: PushupSpec, reps: int = 2) -> list[RepResult]:
    pipeline = run(cfg, pushup_session(spec, reps=reps, noise_px=0.5))
    assert pipeline.session.rep_count == reps
    return pipeline.session.results


# --------------------------------------------------------------------------- geometry


@pytest.mark.parametrize("facing", [1.0, -1.0])
def test_hip_bend_sign_is_sag_positive_pike_negative(facing: float) -> None:
    def bend(spec: PushupSpec) -> float:
        kp = pushup_at(spec, 1.0)
        return hip_bend_deg(kp[KP.L_SHOULDER], kp[KP.L_HIP], kp[KP.L_ANKLE])

    assert bend(PushupSpec(facing=facing)) == pytest.approx(0.0, abs=1e-6)
    assert bend(PushupSpec(facing=facing, hip_bend_deg=20.0)) == pytest.approx(20.0)
    assert bend(PushupSpec(facing=facing, hip_bend_deg=-25.0)) == pytest.approx(-25.0)


def test_features_top_and_bottom() -> None:
    extractor = PushupFeatureExtractor(min_trunk_lean_deg=50.0)
    conf = default_conf("side")
    top = extractor.compute(pushup_at(PushupSpec(), 0.0), conf, 0.0, View.SIDE)
    assert top.in_position
    assert top.elbow_angle == pytest.approx(175.0)
    kp = pushup_at(PushupSpec(), 0.0)
    body = float(np.linalg.norm(kp[KP.L_SHOULDER] - kp[KP.L_ANKLE]))
    arm = 80.0 + 90.0 * math.cos(math.radians(5.0))  # forearm + upper arm, vertical part
    assert top.shoulder_height == pytest.approx(arm / body)
    bottom = extractor.compute(pushup_at(PushupSpec(), 1.0), conf, 1.0, View.SIDE)
    assert bottom.elbow_angle == pytest.approx(85.0)
    assert bottom.shoulder_height < 0.25
    assert bottom.rep_signal == bottom.shoulder_height


def test_no_rep_signal_out_of_position_or_head_on() -> None:
    extractor = PushupFeatureExtractor(min_trunk_lean_deg=50.0)
    conf = default_conf("side")
    head_on = extractor.compute(pushup_at(PushupSpec(), 0.0), conf, 0.0, View.FRONT)
    assert not head_on.in_position and math.isnan(head_on.rep_signal)
    standing = _standing_arms_down()
    upright = extractor.compute(standing, conf, 0.1, View.SIDE)
    assert math.isfinite(upright.shoulder_height)  # arms hang straight: looks like a "top"...
    assert not upright.in_position and math.isnan(upright.rep_signal)  # ...but not a plank


def _standing_arms_down() -> np.ndarray:
    kp = pose_at(SquatSpec(view="side"), 0.0)
    for sh, el, wr in (
        (KP.L_SHOULDER, KP.L_ELBOW, KP.L_WRIST),
        (KP.R_SHOULDER, KP.R_ELBOW, KP.R_WRIST),
    ):
        kp[el] = kp[sh] + np.array([0.0, 60.0])
        kp[wr] = kp[sh] + np.array([0.0, 120.0])
    return kp


# --------------------------------------------------------------------------- rep counting


def test_counts_clean_pushups(cfg: FormGuardConfig) -> None:
    pipeline = run(cfg, pushup_session(PushupSpec(), reps=5))
    assert pipeline.counter.count == 5
    assert pipeline.counter.phase is Phase.TOP


def test_counts_pushups_with_noise_and_either_facing(cfg: FormGuardConfig) -> None:
    for seed, facing in ((0, 1.0), (1, -1.0), (2, 1.0)):
        stream = pushup_session(PushupSpec(facing=facing), reps=6, noise_px=2.0, seed=seed)
        assert run(cfg, stream).counter.count == 6


def test_small_elbow_bends_are_not_reps(cfg: FormGuardConfig) -> None:
    spec = PushupSpec(bottom_elbow_deg=150.0)  # progress only ~0.13
    assert run(cfg, pushup_session(spec, reps=4)).counter.count == 0


def test_very_shallow_pushups_are_counted_and_criticised(cfg: FormGuardConfig) -> None:
    """They used to be ignored, so the athlete got no feedback at all."""
    for r in assess(cfg, PushupSpec(bottom_elbow_deg=130.0), reps=3):
        assert r.labels == (FormLabel.INSUFFICIENT_DEPTH,)


def _session_without_full_return(top: float, reps: int = 4) -> list:
    """Starts with straight arms, but only comes back up to depth fraction ``top`` each time."""
    fps, conf = 30, default_conf("side")
    depth = [0.0] * 45
    previous = 0.0
    for _ in range(reps):
        down = [previous + (1 - previous) * (1 - math.cos(math.pi * i / 25)) / 2 for i in range(25)]
        up = [top + (1 - top) * (1 + math.cos(math.pi * i / 25)) / 2 for i in range(25)]
        depth += down + up
        previous = top
    depth += [top] * 45  # rests there at the end
    return [(i / fps, [detection(pushup_at(PushupSpec(), s), conf)]) for i, s in enumerate(depth)]


@pytest.mark.parametrize("top", [0.0, 0.2, 0.35])
def test_reps_count_without_coming_all_the_way_up(cfg: FormGuardConfig, top: float) -> None:
    assert run(cfg, _session_without_full_return(top)).counter.count == 4


def test_counting_recovers_after_the_camera_moves(cfg: FormGuardConfig) -> None:
    """Seen from another angle the top looks lower: holding still there must be enough."""
    stream = pushup_session(PushupSpec(), reps=2)
    start = stream[-1][0] + 1 / 30
    for t, detections in pushup_session(PushupSpec(), reps=3):
        kp = detections[0].keypoints.copy()
        kp[:, 1] = 500.0 + 0.7 * (kp[:, 1] - 500.0)
        stream.append((start + t, [detection(kp, default_conf("side"))]))
    assert run(cfg, stream).counter.count == 5


def test_bounce_at_the_bottom_is_one_rep(cfg: FormGuardConfig) -> None:
    down = [(1 - math.cos(math.pi * i / 25)) / 2 for i in range(25)]
    bounce = [1.0 - 0.2 * math.sin(math.pi * i / 15) for i in range(30)]  # up by a fifth, twice
    depth = [0.0] * 45 + down + [min(1.0, b) for b in bounce] + down[::-1] + [0.0] * 20
    conf = default_conf("side")
    stream = [(i / 30, [detection(pushup_at(PushupSpec(), s), conf)]) for i, s in enumerate(depth)]
    assert run(cfg, stream).counter.count == 1


def test_standing_person_is_never_calibrated(cfg: FormGuardConfig) -> None:
    kp = _standing_arms_down()
    stream = [(i / 30.0, [detection(kp, default_conf("side"))]) for i in range(90)]
    pipeline = run(cfg, stream)
    assert not pipeline.counter.calibrated


def test_squats_are_not_counted_as_pushups(cfg: FormGuardConfig) -> None:
    pipeline = run(cfg, squat_session(SquatSpec(view="side"), reps=3))
    assert pipeline.counter.count == 0


def test_head_on_view_counts_nothing(cfg: FormGuardConfig) -> None:
    pipeline = run(cfg, pushup_session(PushupSpec(), reps=3), view_mode="front")
    assert not pipeline.counter.calibrated and pipeline.counter.count == 0


# --------------------------------------------------------------------------- form checks


def test_good_pushup_is_correct(cfg: FormGuardConfig) -> None:
    for r in assess(cfg, PushupSpec()):
        assert r.labels == (FormLabel.CORRECT,)
        assert r.score == pytest.approx(100.0)
        assert all(c.status is CheckStatus.PASS for c in r.assessment.checks)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (PushupSpec(bottom_elbow_deg=125.0), FormLabel.INSUFFICIENT_DEPTH),
        (PushupSpec(hip_bend_deg=25.0), FormLabel.HIP_SAG),
        (PushupSpec(hip_bend_deg=-35.0), FormLabel.HIP_PIKE),
        (PushupSpec(top_elbow_deg=130.0), FormLabel.INCOMPLETE_LOCKOUT),
    ],
)
def test_single_pushup_fault_is_detected(
    cfg: FormGuardConfig, spec: PushupSpec, expected: FormLabel
) -> None:
    for r in assess(cfg, spec):
        assert r.labels == (expected,)
        assert r.score < 100.0
        assert r.assessment.feedback == (PushupExercise.feedback[expected],)


def test_small_hip_bend_is_tolerated(cfg: FormGuardConfig) -> None:
    for r in assess(cfg, PushupSpec(hip_bend_deg=8.0)):
        assert r.labels == (FormLabel.CORRECT,)


def test_live_warning_during_sagging_rep(cfg: FormGuardConfig) -> None:
    pipeline = FormGuardPipeline(cfg, exercise="pushup")
    warned = False
    for t, detections in pushup_session(PushupSpec(hip_bend_deg=25.0), reps=1):
        result = pipeline.process_detections(detections, t)
        warned |= FormLabel.HIP_SAG in result.live.warnings
    assert warned


# --------------------------------------------------------------------------- integration


def test_switching_exercise_starts_a_new_session(cfg: FormGuardConfig) -> None:
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    for t, detections in squat_session(SquatSpec(), reps=2):
        pipeline.process_detections(detections, t)
    assert pipeline.session.rep_count == 2
    pipeline.set_exercise("pushup")
    assert pipeline.exercise.name == "pushup"
    assert pipeline.session.rep_count == 0 and not pipeline.counter.calibrated
    for t, detections in pushup_session(PushupSpec(), reps=3):
        pipeline.process_detections(detections, t)
    assert pipeline.session.rep_count == 3
    assert all(r.exercise == "pushup" for r in pipeline.session.results)


def test_pushup_csv_log(cfg: FormGuardConfig, tmp_path: Path) -> None:
    pipeline = FormGuardPipeline(cfg, exercise="pushup")
    logger = CsvRepLogger(tmp_path)
    columns = PushupExercise.csv_columns
    for t, detections in pushup_session(PushupSpec(hip_bend_deg=25.0), reps=2):
        result = pipeline.process_detections(detections, t)
        if result.completed:
            logger.log(result.completed, columns)
    logger.close()
    assert logger.path is not None and "_pushup_" in logger.path.name
    with logger.path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0].keys()) == csv_fields(columns)
    assert [row["hip_sag"] for row in rows] == ["fail", "fail"]
    assert all(float(row["max_hip_sag_deg"]) > 20.0 for row in rows)


@pytest.mark.parametrize("exercise", ["squat", "pushup"])
def test_overlay_draws_every_state(cfg: FormGuardConfig, exercise: str) -> None:
    """Smoke test: the overlay draws calibration, reps, warnings and feedback without errors."""
    pipeline = FormGuardPipeline(cfg, exercise=exercise)
    overlay = Overlay(cfg)
    stream = (
        squat_session(SquatSpec(heel_rise_px=15.0), reps=2)
        if exercise == "squat"
        else pushup_session(PushupSpec(hip_bend_deg=25.0), reps=2)
    )
    stream = [(-1.0, []), *stream]  # also draw "no person detected"
    for t, detections in stream:
        result = pipeline.process_detections(detections, max(t, 0.0))
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        overlay.draw(
            img, result, pipeline.session, fps=30.0, view_mode="auto", exercise=pipeline.exercise
        )
    assert pipeline.session.rep_count == 2
    assert img.any()
