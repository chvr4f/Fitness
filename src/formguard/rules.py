"""Rule-based form checks: the interpretable baseline for the learned classifier.

This module holds the check types shared by every exercise and the squat checks; the push-up
checks live in :mod:`formguard.pushup`.

Each check looks at a completed :class:`~formguard.reps.Rep` and returns PASS, FAIL or N/A.
Lean, valgus and heel lift must persist for ``min_duration_s`` to count, so a single-frame
keypoint glitch never flags a rep.
N/A means the check cannot be judged from the current camera view (for example knee valgus
from the side), so it is reported as "not checked" and never as a pass.

This is form feedback and an injury-*risk* indicator, not a medical diagnosis.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formguard.config import VIEW_NAMES as ALL_VIEWS
from formguard.config import ForwardLeanRuleConfig, SquatRulesConfig
from formguard.features import FrameFeatures, View
from formguard.reps import Rep

FloatArray = NDArray[np.float64]
NAN = float("nan")


class FormLabel(StrEnum):
    CORRECT = "correct"
    INSUFFICIENT_DEPTH = "insufficient_depth"  # squat and push-up
    EXCESSIVE_FORWARD_LEAN = "excessive_forward_lean"  # squat
    KNEE_VALGUS = "knee_valgus"  # squat
    HEEL_LIFT = "heel_lift"  # squat
    HIP_SAG = "hip_sag"  # push-up
    HIP_PIKE = "hip_pike"  # push-up
    INCOMPLETE_LOCKOUT = "incomplete_lockout"  # push-up


SQUAT_ERROR_LABELS: tuple[FormLabel, ...] = (
    FormLabel.INSUFFICIENT_DEPTH,
    FormLabel.EXCESSIVE_FORWARD_LEAN,
    FormLabel.KNEE_VALGUS,
    FormLabel.HEEL_LIFT,
)

SQUAT_FEEDBACK: dict[FormLabel, str] = {
    FormLabel.CORRECT: "Good rep",
    FormLabel.INSUFFICIENT_DEPTH: "Go deeper: hips down to knee height",
    FormLabel.EXCESSIVE_FORWARD_LEAN: "Chest up: too much forward lean",
    FormLabel.KNEE_VALGUS: "Push your knees out over your toes",
    FormLabel.HEEL_LIFT: "Keep your heels on the floor",
}


class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_APPLICABLE = "n/a"


@dataclass(frozen=True)
class CheckResult:
    label: FormLabel
    status: CheckStatus
    value: float  # the rep's measured metric (NaN when not applicable)
    threshold: float
    excess: float  # how far past the threshold, in units of the rule's span (0 unless FAIL)

    @property
    def failed(self) -> bool:
        return self.status is CheckStatus.FAIL


@dataclass(frozen=True)
class RepAssessment:
    checks: tuple[CheckResult, ...]
    messages: Mapping[FormLabel, str]  # the exercise's feedback text per label

    @property
    def failed(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if c.failed)

    @property
    def labels(self) -> tuple[FormLabel, ...]:
        """Failed error labels, or ``(CORRECT,)`` when every applicable check passed."""
        return tuple(c.label for c in self.failed) or (FormLabel.CORRECT,)

    @property
    def feedback(self) -> tuple[str, ...]:
        return tuple(self.messages[label] for label in self.labels)

    def check(self, label: FormLabel) -> CheckResult:
        for c in self.checks:
            if c.label is label:
                return c
        raise KeyError(label)


def rule_applies(views: tuple[str, ...], view: View | None) -> bool:
    """A rule applies in ``view``; with an unknown view only view-independent rules apply."""
    if view is None:
        return set(views) >= set(ALL_VIEWS)
    return view.value in views


def not_applicable(label: FormLabel, threshold: float) -> CheckResult:
    return CheckResult(label, CheckStatus.NOT_APPLICABLE, NAN, threshold, 0.0)


def check_result(label: FormLabel, value: float, threshold: float, excess: float) -> CheckResult:
    """FAIL if ``excess`` (distance past the threshold, in spans) is positive, else PASS."""
    if excess > 0:
        return CheckResult(label, CheckStatus.FAIL, value, threshold, excess)
    return CheckResult(label, CheckStatus.PASS, value, threshold, 0.0)


# --------------------------------------------------------------------------- per-frame metrics


def lean_violation_deg(
    trunk_lean: float | FloatArray, shin_angle: float | FloatArray, cfg: ForwardLeanRuleConfig
) -> float | FloatArray:
    """Degrees past the forward-lean limit (> 0 = too much lean).

    Both conditions must be exceeded: the trunk leans more than ``max_trunk_deg`` from vertical
    AND more than ``max_trunk_minus_shin_deg`` beyond the shin angle. Comparing with the shin
    keeps a balanced deep squat (trunk roughly parallel to the shins) from being flagged.
    """
    return np.minimum(
        np.asarray(trunk_lean) - cfg.max_trunk_deg,
        np.asarray(trunk_lean) - np.asarray(shin_angle) - cfg.max_trunk_minus_shin_deg,
    )


def heel_rise(ankle_y: float | FloatArray, reference: FrameFeatures) -> float | FloatArray:
    """Upward ankle movement since standing, as a fraction of the standing shin length."""
    if not (math.isfinite(reference.ankle_y) and reference.shin_len > 0):
        return np.full_like(np.asarray(ankle_y, dtype=np.float64), np.nan)
    return (reference.ankle_y - np.asarray(ankle_y)) / reference.shin_len


def finite_values(values: FloatArray) -> FloatArray:
    return values[np.isfinite(values)]


def window_frames(rep: Rep[Any], duration_s: float) -> int:
    """Number of frames spanning ``duration_s`` at the rep's frame rate (at least 1)."""
    if duration_s <= 0 or len(rep.frames) < 2:
        return 1
    dt = float(np.median(np.diff(rep.series("t"))))
    return max(1, round(duration_s / dt)) if dt > 0 else 1


def sustained_max(values: FloatArray, window: int) -> float:
    """Highest level the series stays at or above for ``window`` consecutive frames.

    A one-frame keypoint glitch cannot produce a high value this way. NaN frames break a
    window. Returns NaN if no complete window exists.
    """
    if window <= 1:
        finite = finite_values(values)
        return float(finite.max()) if finite.size else NAN
    if values.size < window:
        return NAN
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    complete = np.all(np.isfinite(windows), axis=1)
    if not np.any(complete):
        return NAN
    return float(windows[complete].min(axis=1).max())


def sustained_min(values: FloatArray, window: int) -> float:
    """Lowest level the series stays at or below for ``window`` consecutive frames."""
    return -sustained_max(-values, window)


# --------------------------------------------------------------------------- squat rep checks

SquatRep = Rep[FrameFeatures]


def check_depth(rep: SquatRep, rules: SquatRulesConfig) -> CheckResult:
    cfg = rules.depth
    label = FormLabel.INSUFFICIENT_DEPTH
    values = finite_values(rep.series("hip_rel"))
    if not rule_applies(cfg.views, rep.view) or values.size == 0:
        return not_applicable(label, cfg.max_hip_rel)
    lowest = float(values.min())
    return check_result(label, lowest, cfg.max_hip_rel, (lowest - cfg.max_hip_rel) / cfg.span)


def check_forward_lean(rep: SquatRep, rules: SquatRulesConfig) -> CheckResult:
    cfg = rules.forward_lean
    label = FormLabel.EXCESSIVE_FORWARD_LEAN
    if not rule_applies(cfg.views, rep.view):
        return not_applicable(label, cfg.max_trunk_deg)
    shallow = rep.progress() < cfg.min_progress
    trunk = rep.series("trunk_lean")
    violation = np.asarray(lean_violation_deg(trunk, rep.series("shin_angle"), cfg), dtype=float)
    violation[shallow] = np.nan
    trunk[shallow] = np.nan
    window = window_frames(rep, cfg.min_duration_s)
    worst = sustained_max(violation, window)
    if not math.isfinite(worst):
        return not_applicable(label, cfg.max_trunk_deg)
    trunk_value = sustained_max(trunk, window)
    return check_result(label, trunk_value, cfg.max_trunk_deg, worst / cfg.span_deg)


def check_knee_valgus(rep: SquatRep, rules: SquatRulesConfig) -> CheckResult:
    cfg = rules.knee_valgus
    label = FormLabel.KNEE_VALGUS
    if not rule_applies(cfg.views, rep.view):
        return not_applicable(label, cfg.min_knee_ankle_ratio)
    ratio = rep.series("knee_ankle_ratio")
    ratio[rep.progress() < cfg.min_progress] = np.nan
    lowest = sustained_min(ratio, window_frames(rep, cfg.min_duration_s))
    if not math.isfinite(lowest):
        return not_applicable(label, cfg.min_knee_ankle_ratio)
    excess = (cfg.min_knee_ankle_ratio - lowest) / cfg.span
    return check_result(label, lowest, cfg.min_knee_ankle_ratio, excess)


def check_heel_lift(rep: SquatRep, rules: SquatRulesConfig) -> CheckResult:
    cfg = rules.heel_lift
    label = FormLabel.HEEL_LIFT
    if not rule_applies(cfg.views, rep.view):
        return not_applicable(label, cfg.max_rise)
    rise = np.asarray(heel_rise(rep.series("ankle_y"), rep.reference), dtype=float)
    highest = sustained_max(rise, window_frames(rep, cfg.min_duration_s))
    if not math.isfinite(highest):
        return not_applicable(label, cfg.max_rise)
    return check_result(label, highest, cfg.max_rise, (highest - cfg.max_rise) / cfg.span)


def assess_rep(rep: SquatRep, rules: SquatRulesConfig) -> RepAssessment:
    """Run every squat rule on a completed rep."""
    return RepAssessment(
        checks=(
            check_depth(rep, rules),
            check_forward_lean(rep, rules),
            check_knee_valgus(rep, rules),
            check_heel_lift(rep, rules),
        ),
        messages=SQUAT_FEEDBACK,
    )


# --------------------------------------------------------------------------- live (per-frame)


@dataclass(frozen=True)
class LiveStatus:
    """Per-frame status for the overlay, before the rep is finished."""

    depth_reached: bool = False
    warnings: frozenset[FormLabel] = frozenset()


def live_status(
    f: FrameFeatures,
    progress: float,
    reference: FrameFeatures | None,
    in_rep: bool,
    rules: SquatRulesConfig,
) -> LiveStatus:
    """Same rules as :func:`assess_rep`, evaluated on the current frame for live colouring."""
    view = f.view
    depth_reached = math.isfinite(f.hip_rel) and f.hip_rel <= rules.depth.max_hip_rel
    if not in_rep or not math.isfinite(progress):
        return LiveStatus(depth_reached=depth_reached)

    warnings: set[FormLabel] = set()
    lean = rules.forward_lean
    if (
        rule_applies(lean.views, view)
        and progress >= lean.min_progress
        and float(lean_violation_deg(f.trunk_lean, f.shin_angle, lean)) > 0
    ):
        warnings.add(FormLabel.EXCESSIVE_FORWARD_LEAN)
    valgus = rules.knee_valgus
    if (
        rule_applies(valgus.views, view)
        and progress >= valgus.min_progress
        and f.knee_ankle_ratio < valgus.min_knee_ankle_ratio
    ):
        warnings.add(FormLabel.KNEE_VALGUS)
    heel = rules.heel_lift
    if (
        reference is not None
        and rule_applies(heel.views, view)
        and float(heel_rise(f.ankle_y, reference)) > heel.max_rise
    ):
        warnings.add(FormLabel.HEEL_LIFT)
    return LiveStatus(depth_reached=depth_reached, warnings=frozenset(warnings))
