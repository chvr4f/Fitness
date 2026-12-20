"""The supported exercises: everything the pipeline and the UI need to know about each one.

Both exercises share pose estimation, smoothing, view detection, the rep state machine,
scoring and logging. What differs is listed here: the per-frame features, the rule checks,
the feedback wording, how the skeleton is coloured and which numbers go into the CSV log.

Adding an exercise means: a features dataclass with a ``rep_signal`` (see :mod:`formguard.reps`),
a feature extractor, rule checks, a config section and an :class:`Exercise` subclass here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from formguard import pushup, rules
from formguard.config import (
    EXERCISE_NAMES,
    CalibrationConfig,
    FormGuardConfig,
    PushupConfig,
    RepConfig,
    ScoringConfig,
    SquatConfig,
    Weights,
)
from formguard.features import FeatureExtractor, FrameFeatures, View
from formguard.keypoints import KP
from formguard.pushup import PushupFeatureExtractor, PushupFeatures
from formguard.reps import Rep, RepFrame, depth_progress
from formguard.rules import FormLabel, LiveStatus, RepAssessment
from formguard.scoring import check_penalty, rep_score
from formguard.session import MetricColumn

FloatArray = NDArray[np.float64]
F = TypeVar("F", bound=RepFrame)
F_co = TypeVar("F_co", bound=RepFrame, covariant=True)


class FeatureExtractorLike(Protocol[F_co]):
    """Turns smoothed keypoints of one frame into an exercise's features."""

    def reset(self) -> None: ...

    def compute(
        self,
        kp: FloatArray,
        conf: FloatArray,
        t: float,
        view: View | None,
        lock_side: bool = False,
    ) -> F_co: ...


@dataclass(frozen=True)
class Highlight:
    """Which parts of the skeleton stand out in one frame."""

    bad: frozenset[str]  # segment groups with a fault right now
    good: frozenset[str]  # segment groups that have reached the target depth
    bad_joints: frozenset[int]


@dataclass(frozen=True)
class SkeletonStyle:
    """How the overlay colours the skeleton's segment groups (see ``keypoints.SKELETON``)."""

    active: frozenset[str]  # groups drawn in the main colour; the others are grey
    depth: frozenset[str]  # drawn green once the depth target is reached during a rep
    warnings: Mapping[FormLabel, frozenset[str]]  # drawn red while that live warning is on
    warning_joints: Mapping[FormLabel, tuple[KP, ...]] = field(default_factory=dict)

    def highlight(self, live: LiveStatus, in_rep: bool) -> Highlight:
        bad = {g for label in live.warnings for g in self.warnings.get(label, ())}
        joints = {int(j) for label in live.warnings for j in self.warning_joints.get(label, ())}
        good = self.depth - bad if in_rep and live.depth_reached else frozenset()
        return Highlight(frozenset(bad), frozenset(good), frozenset(joints))


class Exercise(ABC, Generic[F]):
    """One supported exercise. Subclasses set the class attributes and implement the rules."""

    name: str  # config / CLI name
    title: str  # shown in the UI
    setup_hint: str  # banner text while calibrating the rest pose
    views: frozenset[View]  # camera views the exercise can be analysed from
    feedback: Mapping[FormLabel, str]
    skeleton: SkeletonStyle
    csv_columns: tuple[MetricColumn, ...]

    def __init__(
        self,
        calibration: CalibrationConfig,
        reps: RepConfig,
        weights: Weights,
        scoring: ScoringConfig,
    ) -> None:
        self.calibration = calibration
        self.reps = reps
        self._weights = weights
        self._scoring = scoring

    @abstractmethod
    def new_extractor(self) -> FeatureExtractorLike[F]: ...

    @abstractmethod
    def assess(self, rep: Rep[F]) -> RepAssessment:
        """Run every rule check on a completed rep."""

    @abstractmethod
    def live_status(self, f: F, progress: float, reference: F | None, in_rep: bool) -> LiveStatus:
        """Per-frame warnings for the overlay."""

    @abstractmethod
    def depth_target(self, rest_signal: float) -> float:
        """Progress at which the depth check passes, drawn as a line on the depth gauge."""

    def score(self, assessment: RepAssessment) -> float:
        return rep_score(assessment, self._weights, self._scoring)

    def main_fault(self, assessment: RepAssessment) -> FormLabel | None:
        """The failed check that cost the most points (what to correct first), or None."""
        failed = assessment.failed
        if not failed:
            return None
        return max(failed, key=lambda c: check_penalty(c, self._weights, self._scoring)).label


class SquatExercise(Exercise[FrameFeatures]):
    name = "squat"
    title = "back squat"
    setup_hint = "Stand still, full body in view"
    views = frozenset({View.SIDE, View.FRONT})
    feedback = rules.SQUAT_FEEDBACK
    skeleton = SkeletonStyle(
        active=frozenset({"torso", "thigh", "shin"}),
        depth=frozenset({"thigh"}),
        warnings={
            FormLabel.EXCESSIVE_FORWARD_LEAN: frozenset({"torso"}),
            FormLabel.KNEE_VALGUS: frozenset({"thigh"}),
            FormLabel.HEEL_LIFT: frozenset({"shin"}),
        },
        warning_joints={FormLabel.KNEE_VALGUS: (KP.L_KNEE, KP.R_KNEE)},
    )
    csv_columns = (
        MetricColumn(FormLabel.INSUFFICIENT_DEPTH, "min_hip_rel", "depth"),
        MetricColumn(FormLabel.EXCESSIVE_FORWARD_LEAN, "max_trunk_lean_deg", "forward_lean", 1),
        MetricColumn(FormLabel.KNEE_VALGUS, "min_knee_ankle_ratio", "knee_valgus"),
        MetricColumn(FormLabel.HEEL_LIFT, "max_heel_rise", "heel_lift"),
    )

    def __init__(self, cfg: SquatConfig, scoring: ScoringConfig) -> None:
        super().__init__(cfg.calibration, cfg.reps, cfg.weights, scoring)
        self.cfg = cfg

    def new_extractor(self) -> FeatureExtractor:
        return FeatureExtractor()

    def assess(self, rep: Rep[FrameFeatures]) -> RepAssessment:
        return rules.assess_rep(rep, self.cfg.rules)

    def live_status(
        self, f: FrameFeatures, progress: float, reference: FrameFeatures | None, in_rep: bool
    ) -> LiveStatus:
        return rules.live_status(f, progress, reference, in_rep, self.cfg.rules)

    def depth_target(self, rest_signal: float) -> float:
        return float(depth_progress(self.cfg.rules.depth.max_hip_rel, rest_signal))


class PushupExercise(Exercise[PushupFeatures]):
    name = "pushup"
    title = "push-up"
    setup_hint = "Side-on to the camera, hold the top of a push-up"
    views = frozenset({View.SIDE})
    feedback = pushup.PUSHUP_FEEDBACK
    skeleton = SkeletonStyle(
        active=frozenset({"arm", "torso", "thigh", "shin"}),
        depth=frozenset({"arm"}),
        warnings={
            FormLabel.HIP_SAG: frozenset({"torso", "thigh"}),
            FormLabel.HIP_PIKE: frozenset({"torso", "thigh"}),
        },
    )
    csv_columns = (
        MetricColumn(FormLabel.INSUFFICIENT_DEPTH, "min_shoulder_height", "depth"),
        MetricColumn(FormLabel.HIP_SAG, "max_hip_sag_deg", "hip_sag", 1),
        MetricColumn(FormLabel.HIP_PIKE, "max_hip_pike_deg", "hip_pike", 1),
        MetricColumn(FormLabel.INCOMPLETE_LOCKOUT, "top_elbow_deg", "lockout", 1),
    )

    def __init__(self, cfg: PushupConfig, scoring: ScoringConfig) -> None:
        super().__init__(cfg.calibration, cfg.reps, cfg.weights, scoring)
        self.cfg = cfg

    def new_extractor(self) -> PushupFeatureExtractor:
        return PushupFeatureExtractor(self.cfg.min_trunk_lean_deg)

    def assess(self, rep: Rep[PushupFeatures]) -> RepAssessment:
        return pushup.assess_rep(rep, self.cfg.rules)

    def live_status(
        self,
        f: PushupFeatures,
        progress: float,
        reference: PushupFeatures | None,
        in_rep: bool,
    ) -> LiveStatus:
        return pushup.live_status(f, progress, in_rep, self.cfg.rules)

    def depth_target(self, rest_signal: float) -> float:
        return float(depth_progress(self.cfg.rules.depth.max_shoulder_height, rest_signal))


def make_exercise(name: str, cfg: FormGuardConfig) -> Exercise[Any]:
    """The exercise called ``name`` (``squat`` or ``pushup``), configured from ``cfg``."""
    if name == "squat":
        return SquatExercise(cfg.squat, cfg.scoring)
    if name == "pushup":
        return PushupExercise(cfg.pushup, cfg.scoring)
    raise ValueError(f"Unknown exercise {name!r}, expected one of {EXERCISE_NAMES}")
