"""The full per-frame pipeline, shared by the live demo (and later the API and Gradio app).

frame -> pose -> main person -> EMA smoothing -> view -> features -> rep state machine
      -> (on rep completion) rules -> score -> session

Everything exercise-specific (features, rules, feedback) comes from the active
:class:`~formguard.exercises.Exercise`; switch it with :meth:`FormGuardPipeline.set_exercise`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formguard.config import FormGuardConfig
from formguard.exercises import Exercise, FeatureExtractorLike, make_exercise
from formguard.features import KeypointSmoother, View, ViewDetector
from formguard.pose import Detection, MainPersonTracker, PoseEstimator
from formguard.reps import Phase, RepCounter, RepFrame
from formguard.rules import LiveStatus
from formguard.session import RepResult, Session

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FrameResult:
    """Everything the UI needs to draw one frame."""

    t: float
    keypoints: FloatArray | None  # smoothed (17, 2); NaN = missing; None = nobody detected
    box: FloatArray | None
    features: RepFrame | None  # the active exercise's features
    view: View | None
    phase: Phase
    progress: float  # 0 at the top, 1 at the target depth (NaN before calibration)
    calibration: float  # fraction of calibration frames collected (1.0 once calibrated)
    depth_target: float = math.nan  # progress at which the depth rule is satisfied
    live: LiveStatus = field(default_factory=LiveStatus)
    completed: RepResult | None = None  # set on the frame where a rep finishes
    inference_ms: float = math.nan

    @property
    def person_found(self) -> bool:
        return self.keypoints is not None


class FormGuardPipeline:
    """Stateful exercise analysis for one athlete and one camera."""

    def __init__(
        self,
        cfg: FormGuardConfig,
        estimator: PoseEstimator | None = None,
        exercise: str | None = None,
    ) -> None:
        """``exercise`` defaults to ``cfg.exercise``."""
        self.cfg = cfg
        self._estimator = estimator
        self._tracker = MainPersonTracker(cfg.pose.keep_target_iou, cfg.pose.max_lost_frames)
        self._smoother = KeypointSmoother(cfg.smoothing, cfg.pose.kpt_conf)
        self._view = ViewDetector(cfg.view)
        self.session = Session()
        self.exercise: Exercise[Any] = make_exercise(exercise or cfg.exercise, cfg)
        self._features: FeatureExtractorLike[Any] = self.exercise.new_extractor()
        self.counter: RepCounter[Any] = RepCounter(self.exercise.reps, self.exercise.calibration)

    def set_exercise(self, name: str) -> None:
        """Switch exercise. Starts a new session: reps and calibration are per exercise."""
        self.exercise = make_exercise(name, self.cfg)
        self._features = self.exercise.new_extractor()
        self.counter = RepCounter(self.exercise.reps, self.exercise.calibration)
        self.session.reset()

    @property
    def view_mode(self) -> str:
        return self._view.mode

    def set_view_mode(self, mode: str) -> None:
        """``auto``, ``side`` or ``front``."""
        self._view.set_mode(mode)

    def reset(self) -> None:
        """Start a new session: forget reps, scores, calibration and the tracked person."""
        self._tracker.reset()
        self._smoother.reset()
        self._view.reset()
        self._features.reset()
        self.counter.reset()
        self.session.reset()

    def interrupt(self) -> None:
        """The video was paused: forget the rep in progress and the last body position, but keep
        the reps, the scores and the calibration."""
        self._tracker.reset()
        self._smoother.reset()
        self._features.reset()
        self.counter.interrupt()

    def process_frame(self, frame: NDArray[np.uint8], t: float) -> FrameResult:
        """Run pose estimation on a BGR frame captured at time ``t`` (seconds)."""
        if self._estimator is None:
            raise RuntimeError("FormGuardPipeline was created without a PoseEstimator")
        start = time.perf_counter()
        detections = self._estimator.detect(frame)
        inference_ms = (time.perf_counter() - start) * 1000.0
        return self.process_detections(detections, t, inference_ms)

    def process_detections(
        self, detections: Sequence[Detection], t: float, inference_ms: float = math.nan
    ) -> FrameResult:
        """Run everything after the pose model (also used by tests with synthetic poses)."""
        person, is_new = self._tracker.update(detections)
        counter = self.counter
        if person is None:
            counter.update(None)
            return FrameResult(
                t=t,
                keypoints=None,
                box=None,
                features=None,
                view=self._view.view,
                phase=counter.phase,
                progress=math.nan,
                calibration=self._calibration(),
                inference_ms=inference_ms,
            )

        if is_new:
            self._smoother.reset()
            self._features.reset()
        keypoints = self._smoother.update(person.keypoints, person.keypoint_conf)
        allow_switch = not counter.in_rep
        view = self._view.update(keypoints, allow_switch=allow_switch)
        features = self._features.compute(
            keypoints, person.keypoint_conf, t, view, lock_side=counter.in_rep
        )

        exercise = self.exercise
        rep = counter.update(features)
        completed: RepResult | None = None
        if rep is not None:
            assessment = exercise.assess(rep)
            completed = RepResult(exercise.name, rep, assessment, exercise.score(assessment))
            self.session.add(completed)

        progress, rest = counter.progress(features.rep_signal), counter.current_reference
        live = exercise.live_status(features, progress, rest, counter.in_rep)
        return FrameResult(
            t=t,
            keypoints=keypoints,
            box=person.box,
            features=features,
            view=view,
            phase=counter.phase,
            progress=progress,
            calibration=self._calibration(),
            depth_target=exercise.depth_target(rest.rep_signal) if rest is not None else math.nan,
            live=live,
            completed=completed,
            inference_ms=inference_ms,
        )

    def _calibration(self) -> float:
        return self.counter.calibration_fraction
