"""What the push-up form classifier sees: joint paths and measurements of one rep.

Everything is computed from the rep's own keypoints, so a recorded rep and a rep that has just
been finished in front of the camera go through exactly the same code.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from formguard.keypoints import KP

FloatArray = NDArray[np.float64]

#: Per-frame inputs of the networks. Positions are in body lengths from the hands; x grows
#: towards the feet and y upwards, whichever way the athlete faces.
CHANNELS: tuple[str, ...] = (
    *(
        f"{joint}_{axis}"
        for joint in ("shoulder", "elbow", "hip", "knee", "ankle")
        for axis in "xy"
    ),
    "elbow_angle_near",
    "elbow_angle_far",
    "hip_bend",
    "trunk_slope",
)


class Measurements(NamedTuple):
    """One number per question, for the simple models and the rules."""

    lowest_elbow: float  # degrees
    lowest_shoulder: float  # body lengths above the hands
    shoulder_drop: float  # body lengths
    highest_bend: float  # degrees at the hip, > 0 = sagging
    middle_bend: float
    lowest_bend: float  # < 0 = piked
    highest_elbow: float  # degrees, arms at the top


def _pair(kp: FloatArray, left: KP, right: KP) -> FloatArray:
    """``(T, 2)`` mean of a left/right joint; one side alone is used if the other is hidden."""
    pair = kp[:, [int(left), int(right)]]
    seen = np.isfinite(pair).all(axis=2, keepdims=True)
    count = seen.sum(axis=1)
    total = np.where(seen, pair, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _angle(a: FloatArray, b: FloatArray, c: FloatArray) -> FloatArray:
    """Angle at ``b`` in degrees, per frame."""
    u, v = a - b, c - b
    norm = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    cos = np.divide((u * v).sum(axis=1), norm, out=np.full(len(u), np.nan), where=norm > 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _median(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def rep_channels(keypoints: FloatArray, confidence: FloatArray, min_conf: float) -> FloatArray:
    """``(T, len(CHANNELS))`` inputs of one rep; NaN where a joint was not seen."""
    kp = np.array(keypoints, dtype=np.float64)
    kp[confidence < min_conf] = np.nan
    ankle_px = _pair(kp, KP.L_ANKLE, KP.R_ANKLE)
    shoulder_px = _pair(kp, KP.L_SHOULDER, KP.R_SHOULDER)
    hands_px = _pair(kp, KP.L_WRIST, KP.R_WRIST)
    hands = np.array([_median(hands_px[:, 0]), _median(hands_px[:, 1])])
    body = _median(np.linalg.norm(shoulder_px - ankle_px, axis=1))
    facing = np.sign(_median(ankle_px[:, 0] - shoulder_px[:, 0])) or 1.0
    kp = (kp - hands) / body * np.array([facing, -1.0])

    arms = {
        "left": (KP.L_SHOULDER, KP.L_ELBOW, KP.L_WRIST),
        "right": (KP.R_SHOULDER, KP.R_ELBOW, KP.R_WRIST),
    }
    near, far = sorted(
        arms, key=lambda s: -float(np.mean(confidence[:, [int(j) for j in arms[s]]]))
    )
    elbow = {s: _angle(*(kp[:, int(j)] for j in arms[s])) for s in arms}
    near_elbow = kp[:, int(arms[near][1])]

    shoulder = _pair(kp, KP.L_SHOULDER, KP.R_SHOULDER)
    hip = _pair(kp, KP.L_HIP, KP.R_HIP)
    knee = _pair(kp, KP.L_KNEE, KP.R_KNEE)
    ankle = _pair(kp, KP.L_ANKLE, KP.R_ANKLE)
    span = ankle - shoulder
    with np.errstate(divide="ignore", invalid="ignore"):
        line_y = shoulder[:, 1] + span[:, 1] * (hip[:, 0] - shoulder[:, 0]) / span[:, 0]
    bend = (180.0 - _angle(shoulder, hip, ankle)) * np.where(hip[:, 1] < line_y, 1.0, -1.0)
    bend = np.where(np.isfinite(line_y), bend, np.nan)
    trunk = np.degrees(np.arctan2(shoulder[:, 1] - hip[:, 1], np.abs(hip[:, 0] - shoulder[:, 0])))
    return np.column_stack(
        [shoulder, near_elbow, hip, knee, ankle, elbow[near], elbow[far], bend, trunk]
    )


def measure(channels: FloatArray) -> Measurements:
    """Summary of a rep. Percentiles instead of extremes: one bad frame must not decide."""

    def level(name: str, percent: float) -> float:
        values = channels[:, CHANNELS.index(name)]
        values = values[np.isfinite(values)]
        return float(np.percentile(values, percent)) if values.size else float("nan")

    low, high = level("shoulder_y", 5), level("shoulder_y", 95)
    return Measurements(
        lowest_elbow=level("elbow_angle_near", 5),
        lowest_shoulder=low,
        shoulder_drop=high - low,
        highest_bend=level("hip_bend", 90),
        middle_bend=level("hip_bend", 50),
        lowest_bend=level("hip_bend", 10),
        highest_elbow=level("elbow_angle_near", 95),
    )


def resample(channels: FloatArray, frames: int) -> FloatArray:
    """Resample to ``frames`` rows; hidden stretches are interpolated, unseen channels stay NaN."""
    position = np.linspace(0.0, len(channels) - 1.0, frames)
    out = np.full((frames, channels.shape[1]), np.nan)
    for c in range(channels.shape[1]):
        known = np.flatnonzero(np.isfinite(channels[:, c]))
        if known.size:
            out[:, c] = np.interp(position, known, channels[known, c])
    return out
