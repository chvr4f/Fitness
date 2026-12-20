"""Cut recorded side-view push-ups into reps, including very shallow ones.

Reps are cut from the height of the shoulders above the hands, in body lengths. It does not depend
on the elbow, which is hard to see when it points at the camera. Offline the whole recording is
known, so no calibration is needed, hidden joints can be filled in from both sides and the hands
are steadied with a running median. (The live counter in ``reps.py`` uses the same idea frame by
frame.)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

from formguard.data.config import PushupCutConfig
from formguard.data.segment import RepSpan
from formguard.keypoints import KP

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _midpoint(kp: FloatArray, left: KP, right: KP) -> FloatArray:
    """``(T, 2)`` mean of a left/right joint pair; one side alone is used if the other is hidden."""
    pair = kp[:, [int(left), int(right)]]
    seen = np.isfinite(pair).all(axis=2, keepdims=True)
    count = seen.sum(axis=1)
    total = np.where(seen, pair, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _runs(mask: BoolArray) -> list[tuple[int, int]]:
    """``[start, end)`` of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _fill_short_gaps(values: FloatArray, max_gap: int) -> FloatArray:
    """Linear interpolation over NaN gaps of at most ``max_gap`` frames (never at the ends)."""
    filled = values.copy()
    known = np.flatnonzero(np.isfinite(values))
    for a, b in _runs(~np.isfinite(values)):
        if a > 0 and b < len(values) and b - a <= max_gap:
            filled[a:b] = np.interp(np.arange(a, b), known, values[known])
    return filled


def shoulder_height(
    keypoints: FloatArray,
    confidence: FloatArray,
    fps: float,
    min_conf: float,
    min_trunk_lean_deg: float,
    cfg: PushupCutConfig,
) -> FloatArray:
    """Shoulder height above the hands in body lengths, per frame.

    NaN where the joints are hidden or the athlete is not in the push-up position (trunk too
    close to vertical, e.g. kneeling down or standing up).
    """
    kp = np.array(keypoints, dtype=np.float64)
    kp[confidence < min_conf] = np.nan
    shoulder = _midpoint(kp, KP.L_SHOULDER, KP.R_SHOULDER)
    hip = _midpoint(kp, KP.L_HIP, KP.R_HIP)
    ankle = _midpoint(kp, KP.L_ANKLE, KP.R_ANKLE)
    hands = _midpoint(kp, KP.L_WRIST, KP.R_WRIST)[:, 1]

    lengths = np.linalg.norm(shoulder - ankle, axis=1)
    trunk = np.abs(shoulder - hip)
    lean = np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1]))
    if not np.isfinite(lengths).any() or not np.isfinite(hands).any():
        return np.full(len(kp), np.nan)

    # The hands do not move during push-ups, so a running median removes their jitter while
    # still following a hand-held camera.
    known = np.flatnonzero(np.isfinite(hands))
    hands = np.interp(np.arange(len(hands)), known, hands[known])
    hands = median_filter(hands, size=max(1, round(cfg.hand_window_s * fps)), mode="nearest")

    height = (hands - shoulder[:, 1]) / float(np.nanmedian(lengths))
    in_position = np.isfinite(lean) & (lean >= min_trunk_lean_deg)
    return np.where(in_position, height, np.nan)


def cut_pushups(height: FloatArray, fps: float, cfg: PushupCutConfig) -> list[RepSpan]:
    """Reps as top -> bottom -> top spans of the :func:`shoulder_height` signal."""
    measured = np.isfinite(height)
    filled = _fill_short_gaps(height, round(cfg.max_gap_s * fps))
    spans: list[RepSpan] = []
    for a, b in _runs(np.isfinite(filled)):
        h = uniform_filter1d(filled[a:b], size=3, mode="nearest")
        bottoms, _ = find_peaks(
            -h, prominence=cfg.min_drop, distance=max(1, round(cfg.min_duration_s * fps))
        )
        for n, bottom in enumerate(bottoms):
            before = h[bottoms[n - 1] if n else 0 : bottom + 1]
            after = h[bottom : bottoms[n + 1] + 1 if n + 1 < len(bottoms) else len(h)]
            # Leave out rests at the top: start at the last and end at the first frame near it.
            start = bottom - len(before) + 1 + _last_near_top(before, cfg.top_band)
            end = bottom + len(after) - 1 - _last_near_top(after[::-1], cfg.top_band)
            duration = (end - start) / fps
            if not cfg.min_duration_s <= duration <= cfg.max_duration_s:
                continue
            drop, rise = float(before.max() - h[bottom]), float(after.max() - h[bottom])
            if min(drop, rise) < cfg.min_symmetry * max(drop, rise):
                continue  # only half of the rep was filmed
            if measured[a + start : a + end + 1].mean() < cfg.min_measured:
                continue
            spans.append(RepSpan(a + int(start), a + int(end)))
    return spans


def _last_near_top(h: FloatArray, band: float) -> int:
    """Last index of a descent (top ... bottom) still within ``band`` of its full drop."""
    top, bottom = float(h.max()), float(h[-1])
    return int(np.flatnonzero(h >= top - band * (top - bottom))[-1])
