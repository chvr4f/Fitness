"""The full per-frame pipeline, shared by the live demo (and later the API and Gradio app).

frame -> pose -> main person -> EMA smoothing -> view -> features -> rep state machine
      -> (on rep completion) rules -> score -> session
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from formguard.config import FormGuardConfig
from formguard.features import FeatureExtractor, FrameFeatures, KeypointSmoother, View, ViewDetector
from formguard.pose import Detection, MainPersonTracker, PoseEstimator
from formguard.reps import Phase, RepCounter
from formguard.rules import LiveStatus, assess_rep, live_status
from formguard.scoring import rep_score
from formguard.session import RepResult, Session

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FrameResult:
    """Everything the UI needs to draw one frame."""

    t: float
    keypoints: FloatArray | None  # smoothed (17, 2); NaN = missing; None = nobody detected
    box: FloatArray | None
    features: FrameFeatures | None
    view: View | None
    phase: Phase
    progress: float  # 0 standing, 1 hips at knee height (NaN before calibration)
    calibration: float  # fraction of calibration frames collected (1.0 once calibrated)
    depth_target: float = math.nan  # progress at which the depth rule is satisfied
    live: LiveStatus = field(default_factory=LiveStatus)
    completed: RepResult | None = None  # set on the frame where a rep finishes
    inference_ms: float = math.nan

    @property
    def person_found(self) -> bool:
        return self.keypoints is not None


class FormGuardPipeline:
    """Stateful squat analysis for one athlete and one camera."""

    def __init__(self, cfg: FormGuardConfig, estimator: PoseEstimator | None = None) -> None:
        self.cfg = cfg
        self._estimator = estimator
        self._tracker = MainPersonTracker(cfg.pose.keep_target_iou, cfg.pose.max_lost_frames)
        self._smoother = KeypointSmoother(cfg.smoothing, cfg.pose.kpt_conf)
        self._view = ViewDetector(cfg.view)
        self._features = FeatureExtractor()
        self.counter = RepCounter(cfg.reps, cfg.calibration)
        self.session = Session()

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

        rep = counter.update(features)
        completed: RepResult | None = None
        if rep is not None:
            assessment = assess_rep(rep, self.cfg.rules)
            completed = RepResult(rep, assessment, rep_score(assessment, self.cfg.scoring))
            self.session.add(completed)

        progress = counter.progress(features.hip_rel)
        live = live_status(
            features,
            progress,
            counter.current_reference,
            counter.in_rep,
            self.cfg.rules,
            view,
        )
        return FrameResult(
            t=t,
            keypoints=keypoints,
            box=person.box,
            features=features,
            view=view,
            phase=counter.phase,
            progress=progress,
            calibration=self._calibration(),
            depth_target=counter.progress(self.cfg.rules.depth.max_hip_rel),
            live=live,
            completed=completed,
            inference_ms=inference_ms,
        )

    def _calibration(self) -> float:
        return 1.0 if self.counter.calibrated else self.counter.calibration_fraction
