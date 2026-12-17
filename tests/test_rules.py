from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from synth import SquatSpec, squat_session

from formguard.config import FormGuardConfig
from formguard.keypoints import KP
from formguard.pipeline import FormGuardPipeline
from formguard.rules import CheckStatus, FormLabel, sustained_max, sustained_min
from formguard.session import RepResult


def assess(cfg: FormGuardConfig, spec: SquatSpec, reps: int = 2) -> list[RepResult]:
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    for t, detections in squat_session(spec, reps=reps, noise_px=0.5):
        pipeline.process_detections(detections, t)
    assert pipeline.session.rep_count == reps
    return pipeline.session.results


@pytest.mark.parametrize("view", ["side", "front"])
def test_good_squat_is_correct(cfg: FormGuardConfig, view: str) -> None:
    for r in assess(cfg, SquatSpec(view=view)):
        assert r.labels == (FormLabel.CORRECT,)
        assert r.score == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (SquatSpec(view="side", thigh_deg=65.0), FormLabel.INSUFFICIENT_DEPTH),
        (SquatSpec(view="front", thigh_deg=65.0), FormLabel.INSUFFICIENT_DEPTH),
        (SquatSpec(view="side", trunk_deg=65.0, shin_deg=20.0), FormLabel.EXCESSIVE_FORWARD_LEAN),
        (SquatSpec(view="front", knees_out_px=0.0, valgus_px=15.0), FormLabel.KNEE_VALGUS),
        (SquatSpec(view="side", heel_rise_px=15.0), FormLabel.HEEL_LIFT),
    ],
)
def test_single_fault_is_detected(
    cfg: FormGuardConfig, spec: SquatSpec, expected: FormLabel
) -> None:
    for r in assess(cfg, spec):
        assert r.labels == (expected,)
        assert r.score < 100.0
        assert r.assessment.feedback


def test_balanced_deep_lean_is_not_flagged(cfg: FormGuardConfig) -> None:
    # 50 deg trunk lean matched by 45 deg shins: a normal deep bodyweight squat.
    for r in assess(cfg, SquatSpec(view="side", trunk_deg=50.0, shin_deg=45.0)):
        assert FormLabel.EXCESSIVE_FORWARD_LEAN not in r.labels


def test_view_specific_checks_are_not_applicable(cfg: FormGuardConfig) -> None:
    side = assess(cfg, SquatSpec(view="side"))[0].assessment
    assert side.check(FormLabel.KNEE_VALGUS).status is CheckStatus.NOT_APPLICABLE
    assert side.check(FormLabel.EXCESSIVE_FORWARD_LEAN).status is CheckStatus.PASS
    front = assess(cfg, SquatSpec(view="front"))[0].assessment
    assert front.check(FormLabel.EXCESSIVE_FORWARD_LEAN).status is CheckStatus.NOT_APPLICABLE
    assert front.check(FormLabel.HEEL_LIFT).status is CheckStatus.NOT_APPLICABLE
    assert front.check(FormLabel.KNEE_VALGUS).status is CheckStatus.PASS


def test_multiple_faults_stack(cfg: FormGuardConfig) -> None:
    spec = SquatSpec(view="side", thigh_deg=65.0, heel_rise_px=15.0)
    for r in assess(cfg, spec):
        assert set(r.labels) == {FormLabel.INSUFFICIENT_DEPTH, FormLabel.HEEL_LIFT}


def test_worse_fault_scores_lower(cfg: FormGuardConfig) -> None:
    mild = assess(cfg, SquatSpec(view="side", thigh_deg=75.0))[0]
    severe = assess(cfg, SquatSpec(view="side", thigh_deg=60.0))[0]
    assert mild.labels == severe.labels == (FormLabel.INSUFFICIENT_DEPTH,)
    assert severe.score < mild.score


def test_sustained_helpers_ignore_single_frame_spikes() -> None:
    values = np.array([0.0, 0.0, 0.5, 0.0, 0.1, 0.1, 0.1, 0.0])
    assert sustained_max(values, 1) == pytest.approx(0.5)
    assert sustained_max(values, 3) == pytest.approx(0.1)
    assert sustained_min(-values, 3) == pytest.approx(-0.1)
    assert np.isnan(sustained_max(np.array([1.0, np.nan, 1.0]), 2))  # NaN breaks a window


def test_brief_keypoint_glitch_is_not_a_fault(cfg: FormGuardConfig) -> None:
    """A 2-frame ankle jump (detector glitch) must not be reported as heel lift."""
    stream = squat_session(SquatSpec(view="side"), reps=1)
    glitch = {45 + 20, 45 + 21}  # two frames during the descent
    for i in glitch:
        t, (det,) = stream[i]
        jumped = det.keypoints.copy()
        jumped[[KP.L_ANKLE, KP.R_ANKLE], 1] -= 40.0  # 0.4 shin lengths up
        stream[i] = (t, [replace(det, keypoints=jumped)])
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    for t, detections in stream:
        pipeline.process_detections(detections, t)
    (result,) = pipeline.session.results
    assert result.labels == (FormLabel.CORRECT,)
