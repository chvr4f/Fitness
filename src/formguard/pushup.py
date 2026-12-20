"""Push-up analysis: per-frame features and rule-based form checks.

One signal drives both the rep counter and the depth check: how high the shoulders are above the
hands, in body lengths (shoulder to ankle)::

    shoulder_height = (wrist_y - shoulder_y) / |shoulder - ankle|

It is about 0.4 with straight arms and 0.15 to 0.25 at the bottom of a good push-up, whatever the
camera distance. The elbow angle would be the textbook measure of depth, but seen from the side an
elbow that points at the camera looks straight: on the hand-labelled push-ups the shoulder height
found 88 % of the shallow reps and the elbow angle 52 % (README, "Form classifier").

Push-ups are analysed in side view only: head-on, the hip line and the elbow angle are hidden.
Frames that are not side-on, or where the athlete is not in the push-up position (trunk close
to vertical, e.g. standing up), have no rep signal, so nothing is calibrated or counted.

This is form feedback and an injury-*risk* indicator, not a medical diagnosis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from formguard.config import BodyLineRuleConfig, PushupRulesConfig
from formguard.features import (
    SideSelector,
    View,
    angle_deg,
    inclination_deg,
    mean_ignoring_nan,
)
from formguard.keypoints import KP, Side
from formguard.reps import Rep
from formguard.rules import (
    CheckResult,
    FormLabel,
    LiveStatus,
    RepAssessment,
    check_result,
    finite_values,
    not_applicable,
    sustained_max,
    sustained_min,
    window_frames,
)

FloatArray = NDArray[np.float64]
NAN = float("nan")

PUSHUP_ERROR_LABELS: tuple[FormLabel, ...] = (
    FormLabel.INSUFFICIENT_DEPTH,
    FormLabel.HIP_SAG,
    FormLabel.HIP_PIKE,
    FormLabel.INCOMPLETE_LOCKOUT,
)

PUSHUP_FEEDBACK: dict[FormLabel, str] = {
    FormLabel.CORRECT: "Good rep",
    FormLabel.INSUFFICIENT_DEPTH: "Go lower: elbows to 90 degrees",
    FormLabel.HIP_SAG: "Hips sagging: keep your body straight",
    FormLabel.HIP_PIKE: "Hips too high: keep your body straight",
    FormLabel.INCOMPLETE_LOCKOUT: "Straighten your arms fully at the top",
}


# --------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class ArmSide:
    """The joints of one body side used for push-up geometry."""

    shoulder: KP
    elbow: KP
    wrist: KP
    hip: KP
    ankle: KP

    @property
    def indices(self) -> list[int]:
        return [int(j) for j in (self.shoulder, self.elbow, self.wrist, self.hip, self.ankle)]


ARM_SIDES: dict[Side, ArmSide] = {
    Side.LEFT: ArmSide(KP.L_SHOULDER, KP.L_ELBOW, KP.L_WRIST, KP.L_HIP, KP.L_ANKLE),
    Side.RIGHT: ArmSide(KP.R_SHOULDER, KP.R_ELBOW, KP.R_WRIST, KP.R_HIP, KP.R_ANKLE),
}


def hip_bend_deg(shoulder: FloatArray, hip: FloatArray, ankle: FloatArray) -> float:
    """Signed bend at the hip away from the straight shoulder-ankle line, in degrees.

    Positive: the hips sag below the line (towards the floor). Negative: the hips are piked
    above it. Image y points down, so "below" means a larger y. Works whichever way the athlete
    faces. NaN if a point is missing or the body line is close to vertical.
    """
    bend = 180.0 - angle_deg(shoulder, hip, ankle)
    dx = float(shoulder[0] - ankle[0])
    if not math.isfinite(bend) or abs(dx) < 1e-6:
        return NAN
    line_y = ankle[1] + (shoulder[1] - ankle[1]) * (hip[0] - ankle[0]) / dx
    return bend if hip[1] > line_y else -bend


class ArmMetrics(NamedTuple):
    shoulder_height: float
    elbow_angle: float
    hip_bend: float
    trunk_lean: float


def shoulder_height(shoulder: FloatArray, wrist: FloatArray, ankle: FloatArray) -> float:
    """Height of the shoulder above the hand in body lengths; NaN if a point is missing."""
    body = float(np.linalg.norm(shoulder - ankle))
    if not math.isfinite(body) or body < 1e-6:
        return NAN
    return float(wrist[1] - shoulder[1]) / body


def arm_metrics(kp: FloatArray, side: Side) -> ArmMetrics:
    j = ARM_SIDES[side]
    sh, el, wr, hip, ank = kp[j.shoulder], kp[j.elbow], kp[j.wrist], kp[j.hip], kp[j.ankle]
    return ArmMetrics(
        shoulder_height=shoulder_height(sh, wr, ank),
        elbow_angle=angle_deg(sh, el, wr),
        hip_bend=hip_bend_deg(sh, hip, ank),
        trunk_lean=inclination_deg(hip, sh),
    )


# --------------------------------------------------------------------------- features


@dataclass(frozen=True)
class PushupFeatures:
    """Push-up features of one frame. Missing values are NaN."""

    t: float  # seconds since the start of the session/video
    view: View | None
    side: Side  # body side used for the measurements (the one facing the camera)
    in_position: bool  # side view and trunk far enough from vertical (not standing)
    shoulder_height: float  # body lengths above the hands, ~0.4 with straight arms
    elbow_angle: float  # shoulder-elbow-wrist, 180 = straight arm
    hip_bend: float  # degrees, > 0 hips sag, < 0 hips piked
    trunk_lean: float  # hip->shoulder from vertical, 90 = horizontal
    shoulder_height_vel: float  # per second
    elbow_angle_vel: float  # degrees per second

    @property
    def rep_signal(self) -> float:
        """shoulder_height, but only in the push-up position (see :mod:`formguard.reps`)."""
        return self.shoulder_height if self.in_position else NAN


def _velocity(curr: float, prev: float, dt: float) -> float:
    if dt <= 0 or not (math.isfinite(curr) and math.isfinite(prev)):
        return NAN
    return (curr - prev) / dt


class PushupFeatureExtractor:
    """Turns smoothed keypoints into :class:`PushupFeatures`, including velocities."""

    def __init__(self, min_trunk_lean_deg: float) -> None:
        self._min_trunk_lean = min_trunk_lean_deg
        self._sides = SideSelector(joints={s: j.indices for s, j in ARM_SIDES.items()})
        self._prev: PushupFeatures | None = None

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
    ) -> PushupFeatures:
        """Features of one frame. ``lock_side`` keeps the measured body side (used mid-rep)."""
        side = self._sides.update(conf, allow_switch=not lock_side)
        metrics = arm_metrics(kp, side)
        if not math.isfinite(metrics.shoulder_height):
            other = arm_metrics(kp, side.other)
            if math.isfinite(other.shoulder_height):
                metrics, side = other, side.other
        trunk = metrics.trunk_lean
        if not math.isfinite(trunk):  # torso of the measured side hidden: use the other side
            trunk = mean_ignoring_nan(trunk, arm_metrics(kp, side.other).trunk_lean)
        in_position = view is View.SIDE and math.isfinite(trunk) and trunk >= self._min_trunk_lean

        prev = self._prev
        dt = t - prev.t if prev is not None else 0.0
        features = PushupFeatures(
            t=t,
            view=view,
            side=side,
            in_position=in_position,
            shoulder_height=metrics.shoulder_height,
            elbow_angle=metrics.elbow_angle,
            hip_bend=metrics.hip_bend,
            trunk_lean=trunk,
            shoulder_height_vel=_velocity(metrics.shoulder_height, prev.shoulder_height, dt)
            if prev
            else NAN,
            elbow_angle_vel=_velocity(metrics.elbow_angle, prev.elbow_angle, dt) if prev else NAN,
        )
        self._prev = features
        return features


# --------------------------------------------------------------------------- rep checks

PushupRep = Rep[PushupFeatures]


def check_depth(rep: PushupRep, rules: PushupRulesConfig) -> CheckResult:
    """The shoulders must get down to ``max_shoulder_height`` (held for ``min_duration_s``)."""
    cfg = rules.depth
    label = FormLabel.INSUFFICIENT_DEPTH
    limit = cfg.max_shoulder_height
    lowest = sustained_min(rep.series("shoulder_height"), window_frames(rep, cfg.min_duration_s))
    if not math.isfinite(lowest):
        return not_applicable(label, limit)
    return check_result(label, lowest, limit, (lowest - limit) / cfg.span)


def _check_body_line(
    rep: PushupRep, cfg: BodyLineRuleConfig, label: FormLabel, direction: float
) -> CheckResult:
    """Sustained hip bend in ``direction`` (+1 sag, -1 pike) must stay below ``max_deg``."""
    bend = direction * rep.series("hip_bend")
    worst = sustained_max(bend, window_frames(rep, cfg.min_duration_s))
    if not math.isfinite(worst):
        return not_applicable(label, cfg.max_deg)
    return check_result(label, worst, cfg.max_deg, (worst - cfg.max_deg) / cfg.span_deg)


def check_hip_sag(rep: PushupRep, rules: PushupRulesConfig) -> CheckResult:
    return _check_body_line(rep, rules.hip_sag, FormLabel.HIP_SAG, +1.0)


def check_hip_pike(rep: PushupRep, rules: PushupRulesConfig) -> CheckResult:
    return _check_body_line(rep, rules.hip_pike, FormLabel.HIP_PIKE, -1.0)


def check_lockout(rep: PushupRep, rules: PushupRulesConfig) -> CheckResult:
    """The arms must straighten at the top the rep started from (the rep's lead-in frames).

    The rep itself ends while the arms are still extending, so the top before it is used.
    """
    cfg = rules.lockout
    label = FormLabel.INCOMPLETE_LOCKOUT
    top = [f.elbow_angle for f in rep.lead_in if f.t >= rep.start_t - cfg.top_window_s]
    values = finite_values(np.asarray(top, dtype=np.float64))
    if values.size == 0:
        return not_applicable(label, cfg.min_elbow_deg)
    straightest = float(values.max())
    excess = (cfg.min_elbow_deg - straightest) / cfg.span_deg
    return check_result(label, straightest, cfg.min_elbow_deg, excess)


def assess_rep(rep: PushupRep, rules: PushupRulesConfig) -> RepAssessment:
    """Run every push-up rule on a completed rep."""
    return RepAssessment(
        checks=(
            check_depth(rep, rules),
            check_hip_sag(rep, rules),
            check_hip_pike(rep, rules),
            check_lockout(rep, rules),
        ),
        messages=PUSHUP_FEEDBACK,
    )


def live_status(
    f: PushupFeatures, progress: float, in_rep: bool, rules: PushupRulesConfig
) -> LiveStatus:
    """Per-frame version of the rules for live colouring (lockout is judged per rep only)."""
    depth_reached = f.shoulder_height <= rules.depth.max_shoulder_height  # False for NaN
    if not in_rep or not math.isfinite(progress):
        return LiveStatus(depth_reached=depth_reached)
    warnings: set[FormLabel] = set()
    if f.hip_bend > rules.hip_sag.max_deg:
        warnings.add(FormLabel.HIP_SAG)
    if -f.hip_bend > rules.hip_pike.max_deg:
        warnings.add(FormLabel.HIP_PIKE)
    return LiveStatus(depth_reached=depth_reached, warnings=frozenset(warnings))
