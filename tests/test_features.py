from __future__ import annotations

import math

import numpy as np
import pytest
from synth import SquatSpec, default_conf, pose_at

from formguard.config import FormGuardConfig
from formguard.features import (
    FeatureExtractor,
    KeypointSmoother,
    View,
    ViewDetector,
    angle_deg,
    hip_rel,
    inclination_deg,
    knee_ankle_ratio,
)
from formguard.keypoints import KP, Side


def test_angle_and_inclination_basics() -> None:
    a, b, c = np.array([0.0, 0.0]), np.array([0.0, 10.0]), np.array([10.0, 10.0])
    assert angle_deg(a, b, c) == pytest.approx(90.0)
    assert inclination_deg(np.array([0.0, 10.0]), np.array([0.0, 0.0])) == pytest.approx(0.0)
    assert inclination_deg(np.array([0.0, 10.0]), np.array([10.0, 0.0])) == pytest.approx(45.0)
    assert math.isnan(angle_deg(a, b, np.array([np.nan, 0.0])))


def test_hip_rel_standing_parallel_and_below() -> None:
    ankle, knee = np.array([0.0, 200.0]), np.array([0.0, 100.0])
    assert hip_rel(np.array([0.0, 0.0]), knee, ankle) == pytest.approx(1.0)
    assert hip_rel(np.array([-100.0, 100.0]), knee, ankle) == pytest.approx(0.0)
    assert hip_rel(np.array([-100.0, 120.0]), knee, ankle) < 0
    # Knee below the ankle is a bad detection, not a squat.
    assert math.isnan(hip_rel(np.array([0.0, 0.0]), np.array([0.0, 210.0]), ankle))


@pytest.mark.parametrize("view", ["side", "front"])
def test_features_match_synthetic_geometry(view: str) -> None:
    spec = SquatSpec(view=view, thigh_deg=90.0, shin_deg=30.0, trunk_deg=40.0)
    extractor = FeatureExtractor()
    standing = extractor.compute(pose_at(spec, 0.0), default_conf(view), 0.0, View(view))
    assert standing.hip_rel == pytest.approx(1.0)
    if view == "side":
        assert standing.knee_angle == pytest.approx(180.0, abs=1e-3)

    bottom = extractor.compute(pose_at(spec, 1.0), default_conf(view), 1.0, View(view))
    assert bottom.hip_rel == pytest.approx(0.0, abs=1e-9)  # thigh exactly parallel
    if view == "side":
        assert bottom.side is Side.LEFT  # the higher-confidence side
        assert bottom.trunk_lean == pytest.approx(40.0)
        assert bottom.shin_angle == pytest.approx(30.0)
        assert math.isnan(bottom.knee_ankle_ratio)  # ankles overlap side-on
    assert bottom.hip_rel_vel == pytest.approx(-1.0)  # 1.0 -> 0.0 in one second


def test_knee_ankle_ratio_detects_valgus() -> None:
    good = pose_at(SquatSpec(view="front", knees_out_px=9.0), 1.0)
    caved = pose_at(SquatSpec(view="front", knees_out_px=0.0, valgus_px=15.0), 1.0)
    assert knee_ankle_ratio(good) == pytest.approx(1.2)
    assert knee_ankle_ratio(caved) == pytest.approx(30.0 / 45.0)


def test_smoother_blends_holds_and_drops(cfg: FormGuardConfig) -> None:
    smoother = KeypointSmoother(cfg.smoothing, min_conf=0.5)
    xy = np.zeros((17, 2))
    conf = np.ones(17)
    smoother.update(xy, conf)
    out = smoother.update(xy + 10.0, conf)
    assert out[0, 0] == pytest.approx(10.0 * cfg.smoothing.ema_alpha)

    conf_missing = conf.copy()
    conf_missing[KP.NOSE] = 0.1
    for _ in range(cfg.smoothing.max_missing_frames):
        out = smoother.update(xy + 10.0, conf_missing)
        assert np.isfinite(out[KP.NOSE]).all()  # held through short dropouts
    out = smoother.update(xy + 10.0, conf_missing)
    assert np.isnan(out[KP.NOSE]).all()  # dropped after too long


def test_view_detector(cfg: FormGuardConfig) -> None:
    for view in ("side", "front"):
        detector = ViewDetector(cfg.view)
        result = None
        for _ in range(cfg.view.window):
            result = detector.update(pose_at(SquatSpec(view=view), 0.0))
        assert result is View(view)


def test_view_detector_respects_manual_mode_and_lock(cfg: FormGuardConfig) -> None:
    detector = ViewDetector(cfg.view)
    for _ in range(cfg.view.window):
        detector.update(pose_at(SquatSpec(view="side"), 0.0))
    for _ in range(cfg.view.window):  # front-view frames while switching is not allowed
        assert detector.update(pose_at(SquatSpec(view="front"), 0.0), allow_switch=False) is (
            View.SIDE
        )
    detector.set_mode("front")
    assert detector.update(pose_at(SquatSpec(view="side"), 0.0)) is View.FRONT
