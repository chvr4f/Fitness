"""Per-frame geometry: keypoint smoothing, view detection and squat features.

Push-up features live in :mod:`formguard.pushup` and reuse the helpers defined here.

Image coordinates follow OpenCV: x to the right, y DOWN. Angles are in degrees. Missing
values are ``NaN`` throughout, so downstream code can use NumPy's nan-aware reductions.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from formguard.config import SmoothingConfig, ViewConfig
from formguard.keypoints import BODY_SIDES, KP, NUM_KEYPOINTS, Side

FloatArray = NDArray[np.float64]
NAN = float("nan")


class View(StrEnum):
    """Camera viewpoint relative to the athlete."""

    SIDE = "side"
    FRONT = "front"


# --------------------------------------------------------------------------- geometry


def _finite(*points: FloatArray) -> bool:
    return all(bool(np.all(np.isfinite(p))) for p in points)


def angle_deg(a: FloatArray, b: FloatArray, c: FloatArray) -> float:
    """Angle ABC at vertex ``b`` in degrees (180 = straight line). NaN if a point is missing."""
    if not _finite(a, b, c):
        return NAN
    ba, bc = a - b, c - b
    norm = math.hypot(*ba) * math.hypot(*bc)
    if norm < 1e-9:
        return NAN
    cos = float(np.clip(np.dot(ba, bc) / norm, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def inclination_deg(lower: FloatArray, upper: FloatArray) -> float:
    """Angle of segment ``lower -> upper`` from the upward vertical (0 = vertical, 90 = flat)."""
    if not _finite(lower, upper):
        return NAN
    dx, dy = upper - lower
    if math.hypot(dx, dy) < 1e-9:
        return NAN
    return math.degrees(math.atan2(abs(dx), -dy))


def height_ratio(top: FloatArray, joint: FloatArray, end: FloatArray) -> float:
    """``(joint_y - top_y) / (end_y - joint_y)`` for a two-segment limb ``top-joint-end``.

    How far ``top`` is above ``joint``, in units of the lower segment's height: about 1 with the
    limb straight and vertical, 0 with the upper segment horizontal and negative below that.
    It only uses heights, so it works in side and front view. NaN if the lower segment does not
    clearly point down (a bad detection, or a pose that is not this exercise).
    """
    if not _finite(top, joint, end):
        return NAN
    lower_dy = end[1] - joint[1]
    lower_len = math.hypot(*(end - joint))
    if lower_len < 1e-6 or lower_dy <= 0.2 * lower_len:
        return NAN
    return float((joint[1] - top[1]) / lower_dy)


def hip_rel(hip: FloatArray, knee: FloatArray, ankle: FloatArray) -> float:
    """Squat depth ratio ``(knee_y - hip_y) / (ankle_y - knee_y)``.

    About 1 standing, 0 with the hip joint level with the knee joint (thigh parallel) and
    negative below parallel.
    """
    return height_ratio(hip, knee, ankle)


class LegMetrics(NamedTuple):
    """Geometry of one body side (shoulder-hip-knee-ankle chain)."""

    hip_rel: float
    knee_angle: float
    hip_angle: float
    trunk_lean: float
    shin_angle: float
    ankle_y: float
    shin_len: float


def leg_metrics(kp: FloatArray, side: Side) -> LegMetrics:
    joints = BODY_SIDES[side]
    sh, hip, knee, ankle = kp[joints.shoulder], kp[joints.hip], kp[joints.knee], kp[joints.ankle]
    return LegMetrics(
        hip_rel=hip_rel(hip, knee, ankle),
        knee_angle=angle_deg(hip, knee, ankle),
        hip_angle=angle_deg(sh, hip, knee),
        trunk_lean=inclination_deg(hip, sh),
        shin_angle=inclination_deg(ankle, knee),
        ankle_y=float(ankle[1]),
        shin_len=math.hypot(*(knee - ankle)) if _finite(knee, ankle) else NAN,
    )


def mean_ignoring_nan(a: float, b: float) -> float:
    """Mean of two values ignoring NaN (NaN if both are missing)."""
    if math.isfinite(a) and math.isfinite(b):
        return (a + b) / 2.0
    if math.isfinite(a):
        return a
    return b if math.isfinite(b) else NAN


def mean_leg_metrics(a: LegMetrics, b: LegMetrics) -> LegMetrics:
    return LegMetrics(*(mean_ignoring_nan(x, y) for x, y in zip(a, b, strict=True)))


def knee_ankle_ratio(kp: FloatArray) -> float:
    """Horizontal knee separation / ankle separation (front view; < 1 = knees caving in)."""
    lk, rk, la, ra = kp[KP.L_KNEE], kp[KP.R_KNEE], kp[KP.L_ANKLE], kp[KP.R_ANKLE]
    if not _finite(lk, rk, la, ra):
        return NAN
    ankle_width = abs(la[0] - ra[0])
    shin_ref = (math.hypot(*(lk - la)) + math.hypot(*(rk - ra))) / 2.0
    # Ankles almost on top of each other (e.g. side view): ratio is meaningless.
    if ankle_width < 0.1 * shin_ref or ankle_width < 1e-6:
        return NAN
    return float(abs(lk[0] - rk[0]) / ankle_width)


def shoulder_width_ratio(kp: FloatArray) -> float:
    """Horizontal shoulder width / torso length: ~0.7 facing the camera, ~0 side-on."""
    ls, rs = kp[KP.L_SHOULDER], kp[KP.R_SHOULDER]
    hips = [h for h in (kp[KP.L_HIP], kp[KP.R_HIP]) if _finite(h)]
    ls_ok, rs_ok = _finite(ls), _finite(rs)
    if not hips or not (ls_ok or rs_ok):
        return NAN
    if ls_ok != rs_ok:
        return 0.0  # only one shoulder visible: the other is hidden behind the body
    torso = math.hypot(*((ls + rs) / 2.0 - np.mean(hips, axis=0)))
    if torso < 1e-6:
        return NAN
    return float(abs(ls[0] - rs[0]) / torso)


# --------------------------------------------------------------------------- stateful helpers


class KeypointSmoother:
    """Per-keypoint exponential moving average that holds briefly through dropouts."""

    def __init__(self, cfg: SmoothingConfig, min_conf: float) -> None:
        self._alpha = cfg.ema_alpha
        self._max_missing = cfg.max_missing_frames
        self._min_conf = min_conf
        self.reset()

    def reset(self) -> None:
        self._state: FloatArray = np.full((NUM_KEYPOINTS, 2), np.nan)
        self._missing = np.zeros(NUM_KEYPOINTS, dtype=np.int64)

    def update(self, xy: FloatArray, conf: FloatArray) -> FloatArray:
        """Feed raw keypoints ``(17, 2)`` and confidences ``(17,)``; return smoothed ``(17, 2)``."""
        visible = (conf >= self._min_conf) & np.all(np.isfinite(xy), axis=1)
        fresh = visible & np.isnan(self._state[:, 0])
        blend = visible & ~fresh
        self._state[fresh] = xy[fresh]
        self._state[blend] = self._alpha * xy[blend] + (1.0 - self._alpha) * self._state[blend]
        self._missing[visible] = 0
        self._missing[~visible] += 1
        self._state[self._missing > self._max_missing] = np.nan
        return self._state.copy()


class ViewDetector:
    """Detects side vs front view from the shoulder-width / torso-length ratio.

    Uses a median over recent frames with a dead band between the two thresholds, and only
    switches view when allowed (the pipeline forbids switching in the middle of a rep).
    """

    def __init__(self, cfg: ViewConfig) -> None:
        self._cfg = cfg
        self.mode = cfg.mode
        self._ratios: deque[float] = deque(maxlen=cfg.window)
        self._view: View | None = None

    def reset(self) -> None:
        self._ratios.clear()
        self._view = None

    def set_mode(self, mode: str) -> None:
        if mode not in ("auto", View.SIDE, View.FRONT):
            raise ValueError(f"Unknown view mode {mode!r}")
        self.mode = mode
        if mode == "auto":
            self._view = None

    @property
    def view(self) -> View | None:
        return View(self.mode) if self.mode != "auto" else self._view

    @property
    def last_ratio(self) -> float:
        return float(np.median(self._ratios)) if self._ratios else NAN

    def update(self, kp: FloatArray, allow_switch: bool = True) -> View | None:
        ratio = shoulder_width_ratio(kp)
        if math.isfinite(ratio):
            self._ratios.append(ratio)
        if self.mode != "auto":
            return View(self.mode)
        if len(self._ratios) < max(3, self._cfg.window // 2):
            return self._view
        median = float(np.median(self._ratios))
        if self._view is None:
            midpoint = (self._cfg.side_max_ratio + self._cfg.front_min_ratio) / 2.0
            self._view = View.SIDE if median < midpoint else View.FRONT
        elif allow_switch:
            if median <= self._cfg.side_max_ratio:
                self._view = View.SIDE
            elif median >= self._cfg.front_min_ratio:
                self._view = View.FRONT
        return self._view


class SideSelector:
    """In side view, picks the body side facing the camera (higher keypoint confidence).

    ``joints`` lists the keypoints scored for each side (default: shoulder, hip, knee, ankle).
    """

    def __init__(
        self,
        alpha: float = 0.2,
        margin: float = 0.05,
        joints: Mapping[Side, Sequence[int]] | None = None,
    ) -> None:
        self._alpha = alpha
        self._margin = margin
        self._joints = joints or {side: body.indices for side, body in BODY_SIDES.items()}
        self.reset()

    def reset(self) -> None:
        self._scores: dict[Side, float] = {}
        self.side: Side | None = None

    def update(self, conf: FloatArray, allow_switch: bool = True) -> Side:
        for side, joints in self._joints.items():
            score = float(np.mean(conf[list(joints)]))
            prev = self._scores.get(side)
            self._scores[side] = score if prev is None else prev + self._alpha * (score - prev)
        best = max(self._scores, key=lambda s: self._scores[s])
        if self.side is None or (
            allow_switch and self._scores[best] > self._scores[self.side] + self._margin
        ):
            self.side = best
        return self.side


# --------------------------------------------------------------------------- features


@dataclass(frozen=True)
class FrameFeatures:
    """Squat features of one frame. Missing values are NaN."""

    t: float  # seconds since the start of the session/video
    view: View | None
    side: Side | None  # side used for single-side metrics (None = mean of both sides)
    hip_rel: float
    knee_angle: float  # hip-knee-ankle, 180 = straight leg
    hip_angle: float  # shoulder-hip-knee, 180 = upright
    trunk_lean: float  # hip->shoulder from vertical, 0 = upright
    shin_angle: float  # ankle->knee from vertical, 0 = vertical shin
    knee_ankle_ratio: float  # knee width / ankle width (front view)
    ankle_y: float  # pixels, used for heel-lift detection
    shin_len: float  # pixels, scale reference
    hip_rel_vel: float  # per second
    knee_angle_vel: float  # degrees per second
    trunk_lean_vel: float  # degrees per second

    @property
    def rep_signal(self) -> float:
        """The value the rep counter tracks (see :mod:`formguard.reps`)."""
        return self.hip_rel

    @property
    def valid(self) -> bool:
        """True if depth (hip_rel) could be measured, which rep counting needs."""
        return math.isfinite(self.hip_rel)


def _velocity(curr: float, prev: float, dt: float) -> float:
    if dt <= 0 or not (math.isfinite(curr) and math.isfinite(prev)):
        return NAN
    return (curr - prev) / dt


class FeatureExtractor:
    """Turns smoothed keypoints into :class:`FrameFeatures`, including velocities."""

    def __init__(self) -> None:
        self._sides = SideSelector()
        self._prev: FrameFeatures | None = None

    def reset(self) -> None:
        self._sides.reset()
        self._prev = None

    def compute(
        self,
        kp: FloatArray,
        conf: FloatArray,
        t: float,
        view: View | None,
        lock_side: bool = False,
    ) -> FrameFeatures:
        """Features of one frame. ``lock_side`` keeps the side-view body side (used mid-rep)."""
        side: Side | None
        if view is View.SIDE:
            side = self._sides.update(conf, allow_switch=not lock_side)
            metrics = leg_metrics(kp, side)
            if not math.isfinite(metrics.hip_rel):
                other = leg_metrics(kp, side.other)
                if math.isfinite(other.hip_rel):
                    metrics, side = other, side.other
        else:
            side = None
            metrics = mean_leg_metrics(leg_metrics(kp, Side.LEFT), leg_metrics(kp, Side.RIGHT))

        prev = self._prev
        dt = t - prev.t if prev is not None else 0.0
        features = FrameFeatures(
            t=t,
            view=view,
            side=side,
            hip_rel=metrics.hip_rel,
            knee_angle=metrics.knee_angle,
            hip_angle=metrics.hip_angle,
            trunk_lean=metrics.trunk_lean,
            shin_angle=metrics.shin_angle,
            knee_ankle_ratio=knee_ankle_ratio(kp),
            ankle_y=metrics.ankle_y,
            shin_len=metrics.shin_len,
            hip_rel_vel=_velocity(metrics.hip_rel, prev.hip_rel, dt) if prev else NAN,
            knee_angle_vel=_velocity(metrics.knee_angle, prev.knee_angle, dt) if prev else NAN,
            trunk_lean_vel=_velocity(metrics.trunk_lean, prev.trunk_lean, dt) if prev else NAN,
        )
        self._prev = features
        return features
