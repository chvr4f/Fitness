"""Synthetic COCO-17 squat sequences with known ground truth, for testing without a camera.

A 2D stick figure (shin = thigh = 100 px, torso = 120 px) squats in side or front view. Each
fault is a separate knob, so tests can check that exactly that fault is detected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from formguard.keypoints import KP, NUM_KEYPOINTS
from formguard.pose import Detection

FloatArray = NDArray[np.float64]

SHIN = 100.0
THIGH = 100.0
TORSO = 120.0
FLOOR_Y = 640.0
CENTER_X = 400.0


@dataclass(frozen=True)
class SquatSpec:
    view: str = "side"
    thigh_deg: float = 100.0  # thigh angle from vertical at the bottom (90 = parallel)
    shin_deg: float = 35.0  # shin angle from vertical at the bottom
    trunk_deg: float = 40.0  # trunk angle from vertical at the bottom
    knees_out_px: float = 6.0  # front view: knees move outward by this at the bottom
    valgus_px: float = 0.0  # front view: knees move inward by this at the bottom
    heel_rise_px: float = 0.0  # whole body rises by this at the bottom (heels up)
    down_s: float = 1.0
    up_s: float = 1.0
    rest_s: float = 0.8


def pose_at(spec: SquatSpec, s: float) -> FloatArray:
    """Keypoints (17, 2) at squat depth fraction ``s`` in [0, 1] (0 = standing)."""
    th_t = math.radians(spec.thigh_deg * s)
    th_s = math.radians(spec.shin_deg * s)
    th_b = math.radians(spec.trunk_deg * s)
    lift = spec.heel_rise_px * s
    kp = np.zeros((NUM_KEYPOINTS, 2))

    if spec.view == "side":
        # Athlete faces +x. Left side is nearest the camera; right side is offset slightly.
        for offset, (sh, hip, knee, ankle, elbow, wrist) in (
            (0.0, (KP.L_SHOULDER, KP.L_HIP, KP.L_KNEE, KP.L_ANKLE, KP.L_ELBOW, KP.L_WRIST)),
            (4.0, (KP.R_SHOULDER, KP.R_HIP, KP.R_KNEE, KP.R_ANKLE, KP.R_ELBOW, KP.R_WRIST)),
        ):
            a = np.array([CENTER_X + offset, FLOOR_Y - lift])
            k = a + SHIN * np.array([math.sin(th_s), -math.cos(th_s)])
            h = k + THIGH * np.array([-math.sin(th_t), -math.cos(th_t)])
            sho = h + TORSO * np.array([math.sin(th_b), -math.cos(th_b)])
            kp[ankle], kp[knee], kp[hip], kp[sh] = a, k, h, sho
            kp[elbow] = sho + np.array([45.0, 5.0])
            kp[wrist] = sho + np.array([90.0, 5.0])
        head = kp[KP.L_SHOULDER] + 40.0 * np.array([math.sin(th_b), -math.cos(th_b)])
        kp[KP.NOSE] = head + np.array([12.0, 0.0])
        kp[KP.L_EYE] = kp[KP.R_EYE] = head + np.array([8.0, -6.0])
        kp[KP.L_EAR] = kp[KP.R_EAR] = head + np.array([-6.0, -4.0])
        return kp

    # Front view: athlete faces the camera, so their left side is on the image right.
    knee_dx = spec.knees_out_px * s - spec.valgus_px * s
    ankle_y = FLOOR_Y - lift
    knee_y = ankle_y - SHIN * math.cos(th_s)
    hip_y = knee_y - THIGH * math.cos(th_t)
    sh_y = hip_y - TORSO * math.cos(th_b)
    for sign, (sh, hip, knee, ankle, elbow, wrist) in (
        (1.0, (KP.L_SHOULDER, KP.L_HIP, KP.L_KNEE, KP.L_ANKLE, KP.L_ELBOW, KP.L_WRIST)),
        (-1.0, (KP.R_SHOULDER, KP.R_HIP, KP.R_KNEE, KP.R_ANKLE, KP.R_ELBOW, KP.R_WRIST)),
    ):
        kp[ankle] = (CENTER_X + sign * 45.0, ankle_y)
        kp[knee] = (CENTER_X + sign * (45.0 + knee_dx), knee_y)
        kp[hip] = (CENTER_X + sign * 32.0, hip_y)
        kp[sh] = (CENTER_X + sign * 45.0, sh_y)
        kp[elbow] = (CENTER_X + sign * 55.0, sh_y + 40.0)
        kp[wrist] = (CENTER_X + sign * 50.0, sh_y + 75.0)
    kp[KP.NOSE] = (CENTER_X, sh_y - 45.0)
    kp[KP.L_EYE], kp[KP.R_EYE] = (CENTER_X + 8, sh_y - 52.0), (CENTER_X - 8, sh_y - 52.0)
    kp[KP.L_EAR], kp[KP.R_EAR] = (CENTER_X + 16, sh_y - 48.0), (CENTER_X - 16, sh_y - 48.0)
    return kp


def depth_profile(spec: SquatSpec, reps: int, fps: float, lead_s: float) -> list[float]:
    """Depth fraction per frame: stand ``lead_s``, then ``reps`` smooth squats with rests."""
    values = [0.0] * int(lead_s * fps)
    for _ in range(reps):
        down, up = int(spec.down_s * fps), int(spec.up_s * fps)
        values += [0.5 * (1 - math.cos(math.pi * i / down)) for i in range(down)]
        values += [0.5 * (1 + math.cos(math.pi * i / up)) for i in range(up)]
        values += [0.0] * int(spec.rest_s * fps)
    return values


def detection(kp: FloatArray, conf: FloatArray | None = None, offset_x: float = 0.0) -> Detection:
    pts = kp + np.array([offset_x, 0.0])
    lo, hi = pts.min(axis=0) - 20.0, pts.max(axis=0) + 20.0
    return Detection(
        box=np.array([lo[0], lo[1], hi[0], hi[1]]),
        score=0.9,
        keypoints=pts,
        keypoint_conf=conf if conf is not None else default_conf(),
    )


def default_conf(view: str = "side") -> FloatArray:
    conf = np.full(NUM_KEYPOINTS, 0.9)
    if view == "side":
        conf[[KP.R_SHOULDER, KP.R_HIP, KP.R_KNEE, KP.R_ANKLE]] = 0.6  # far side less certain
    return conf


def squat_session(
    spec: SquatSpec,
    reps: int,
    fps: float = 30.0,
    lead_s: float = 1.5,
    noise_px: float = 0.0,
    seed: int = 0,
) -> list[tuple[float, list[Detection]]]:
    """Synthetic ``(t, detections)`` stream for ``FormGuardPipeline.process_detections``."""
    rng = np.random.default_rng(seed)
    conf = default_conf(spec.view)
    stream: list[tuple[float, list[Detection]]] = []
    for i, s in enumerate(depth_profile(spec, reps, fps, lead_s)):
        kp = pose_at(spec, s)
        if noise_px > 0:
            kp = kp + rng.normal(0.0, noise_px, kp.shape)
        stream.append((i / fps, [detection(kp, conf)]))
    return stream
