"""Offline rep segmentation for recorded data, using the same state machine as the live demo.

Live, the standing pose is calibrated from the first second. Offline the whole recording is
known, so the standing pose is estimated from the most upright frames of the sequence instead.
The datasets are squat-only, so this works on squat :class:`FrameFeatures`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from formguard.config import CalibrationConfig, RepConfig
from formguard.features import FeatureExtractor, FrameFeatures, View, shoulder_width_ratio
from formguard.reps import RepCounter, rest_pose

FloatArray = NDArray[np.float64]

#: Frames within this fraction of the most upright hip_rel are treated as standing.
STANDING_BAND = 0.05


@dataclass(frozen=True)
class RepSpan:
    start: int  # first frame index (inclusive)
    end: int  # last frame index (inclusive)

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def sequence_features(
    keypoints: FloatArray,
    confidence: FloatArray,
    t: FloatArray,
    view: View | None,
    min_conf: float,
) -> list[FrameFeatures]:
    """Per-frame features of a ``(T, 17, 2)`` keypoint sequence (low-confidence joints = NaN)."""
    extractor = FeatureExtractor()
    features: list[FrameFeatures] = []
    for i in range(keypoints.shape[0]):
        kp = np.array(keypoints[i], dtype=np.float64)
        kp[confidence[i] < min_conf] = np.nan
        features.append(extractor.compute(kp, confidence[i], float(t[i]), view))
    return features


def estimate_standing(
    features: Sequence[FrameFeatures], calib_cfg: CalibrationConfig
) -> FrameFeatures | None:
    """Standing pose from the most upright frames, or None if the athlete never stands up."""
    hip_rel = np.array([f.hip_rel for f in features])
    finite = hip_rel[np.isfinite(hip_rel)]
    if finite.size < 3:
        return None
    level = float(np.percentile(finite, 90))
    if level < calib_cfg.min_signal:
        return None
    upright = [f for f in features if f.valid and f.hip_rel >= level * (1.0 - STANDING_BAND)]
    return rest_pose(upright)


def segment_reps(
    features: Sequence[FrameFeatures], reps_cfg: RepConfig, calib_cfg: CalibrationConfig
) -> list[RepSpan]:
    """Find completed reps in a recorded sequence."""
    reference = estimate_standing(features, calib_cfg)
    if reference is None:
        return []
    counter: RepCounter[FrameFeatures] = RepCounter(reps_cfg, calib_cfg)
    counter.calibrate(reference)
    index = {id(f): i for i, f in enumerate(features)}
    spans: list[RepSpan] = []
    for i, f in enumerate(features):
        rep = counter.update(f)
        if rep is not None:
            spans.append(RepSpan(index[id(rep.frames[0])], i))
    return spans


def detect_view(keypoints: FloatArray, side_max: float, front_min: float) -> str:
    """``side`` / ``front`` / ``diagonal`` / ``unknown`` from the median shoulder-width ratio."""
    ratios = [shoulder_width_ratio(kp) for kp in keypoints]
    finite = [r for r in ratios if math.isfinite(r)]
    if not finite:
        return "unknown"
    median = float(np.median(finite))
    if median <= side_max:
        return "side"
    if median >= front_min:
        return "front"
    return "diagonal"
