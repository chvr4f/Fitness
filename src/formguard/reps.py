"""Rep segmentation: a hysteresis state machine on squat depth progress.

``progress = 1 - hip_rel / standing_hip_rel`` is 0 when standing and 1 when the hips reach knee
height, so the same thresholds work for any body size, camera distance and side/front view.

States::

    CALIBRATING -> STANDING -> DESCENDING -> BOTTOM -> ASCENDING -> STANDING (rep counted)

A rep is counted only if it went deep enough (``min_depth_progress``), lasted a plausible time
and returned to standing. Half bends, keypoint jitter and lost tracking do not count.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from formguard.config import CalibrationConfig, RepConfig
from formguard.features import FrameFeatures, View

FloatArray = NDArray[np.float64]
NAN = float("nan")


class Phase(StrEnum):
    CALIBRATING = "calibrating"
    STANDING = "standing"
    DESCENDING = "descending"
    BOTTOM = "bottom"
    ASCENDING = "ascending"


ACTIVE_PHASES = frozenset({Phase.DESCENDING, Phase.BOTTOM, Phase.ASCENDING})


def depth_progress(hip_rel: float | FloatArray, standing_hip_rel: float) -> float | FloatArray:
    """0 when standing, 1 with the hips at knee height, > 1 below parallel."""
    return 1.0 - hip_rel / standing_hip_rel


def _nanmedian(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else NAN


@dataclass(frozen=True)
class StandingReference:
    """The athlete's standing pose, used to normalise depth and detect heel lift / valgus."""

    hip_rel: float
    ankle_y: float
    shin_len: float
    knee_ankle_ratio: float

    @classmethod
    def from_frames(cls, frames: Iterable[FrameFeatures]) -> StandingReference:
        frames = list(frames)
        return cls(
            hip_rel=_nanmedian(f.hip_rel for f in frames),
            ankle_y=_nanmedian(f.ankle_y for f in frames),
            shin_len=_nanmedian(f.shin_len for f in frames),
            knee_ankle_ratio=_nanmedian(f.knee_ankle_ratio for f in frames),
        )

    def blended(self, f: FrameFeatures, alpha: float) -> StandingReference:
        """Exponential update towards frame ``f`` (NaN values in ``f`` are ignored)."""

        def mix(old: float, new: float) -> float:
            if not math.isfinite(new):
                return old
            if not math.isfinite(old):
                return new
            return old + alpha * (new - old)

        return StandingReference(
            hip_rel=mix(self.hip_rel, f.hip_rel),
            ankle_y=mix(self.ankle_y, f.ankle_y),
            shin_len=mix(self.shin_len, f.shin_len),
            knee_ankle_ratio=mix(self.knee_ankle_ratio, f.knee_ankle_ratio),
        )


@dataclass(frozen=True)
class Rep:
    """One completed squat repetition and its per-frame features."""

    index: int  # 1-based rep number within the session
    frames: tuple[FrameFeatures, ...]
    reference: StandingReference  # standing pose when this rep started
    standing_hip_rel: float  # session baseline used to compute progress
    view: View | None  # view at the start of the rep

    @property
    def start_t(self) -> float:
        return self.frames[0].t

    @property
    def end_t(self) -> float:
        return self.frames[-1].t

    @property
    def duration_s(self) -> float:
        return self.end_t - self.start_t

    def series(self, name: str) -> FloatArray:
        """Per-frame values of one :class:`FrameFeatures` field, e.g. ``rep.series("hip_rel")``."""
        return np.array([getattr(f, name) for f in self.frames], dtype=np.float64)

    def progress(self) -> FloatArray:
        return np.asarray(depth_progress(self.series("hip_rel"), self.standing_hip_rel))

    @property
    def bottom_t(self) -> float:
        prog = self.progress()
        if not np.any(np.isfinite(prog)):
            return NAN
        return self.frames[int(np.nanargmax(prog))].t


class RepCounter:
    """Counts squat reps from a stream of :class:`FrameFeatures`."""

    def __init__(self, reps_cfg: RepConfig, calib_cfg: CalibrationConfig) -> None:
        self._cfg = reps_cfg
        self._calib_cfg = calib_cfg
        self.reset()

    def reset(self) -> None:
        """Forget everything, including the standing calibration."""
        self.phase = Phase.CALIBRATING
        self.count = 0
        self.standing: StandingReference | None = None
        self.last_progress = NAN
        self._calib: deque[FrameFeatures] = deque(maxlen=self._calib_cfg.frames)
        self._buffer: list[FrameFeatures] = []
        self._max_progress = 0.0
        self._missing = 0
        self._armed = False  # a new rep may start only after a clean standing frame
        self._rep_reference: StandingReference | None = None
        self._rep_view: View | None = None

    @property
    def calibrated(self) -> bool:
        return self.standing is not None

    @property
    def in_rep(self) -> bool:
        return self.phase in ACTIVE_PHASES

    @property
    def current_reference(self) -> StandingReference | None:
        """Reference for the rep in progress (falls back to the session standing pose)."""
        return self._rep_reference if self.in_rep else self.standing

    @property
    def calibration_fraction(self) -> float:
        return len(self._calib) / self._calib_cfg.frames

    def calibrate(self, reference: StandingReference) -> None:
        """Set the standing pose directly (offline use, where it is estimated from a whole video).

        The next rep starts only after a clean standing frame, as after a tracking loss.
        """
        self.standing = reference
        self._abort()

    def progress(self, hip_rel: float) -> float:
        if self.standing is None or not math.isfinite(hip_rel):
            return NAN
        return float(depth_progress(hip_rel, self.standing.hip_rel))

    def update(self, f: FrameFeatures | None) -> Rep | None:
        """Feed one frame (``None`` = athlete not detected). Returns a Rep when one completes."""
        if f is None or not f.valid:
            self._on_missing()
            return None
        self._missing = 0

        if self.phase is Phase.CALIBRATING:
            self._calibrate(f)
            return None

        p = self.progress(f.hip_rel)
        self.last_progress = p
        if self.phase is Phase.STANDING:
            self._on_standing(f, p)
            return None
        return self._on_active(f, p)

    # ------------------------------------------------------------------ state handlers

    def _on_missing(self) -> None:
        self._missing += 1
        self.last_progress = NAN
        if self.phase is Phase.CALIBRATING:
            self._calib.clear()
        elif self._missing > self._cfg.max_missing_frames:
            # Lost for too long (mid-rep or while standing): the athlete may come back in the
            # middle of a squat, so wait for a clean standing frame before the next rep.
            self._abort()

    def _calibrate(self, f: FrameFeatures) -> None:
        self._calib.append(f)
        if len(self._calib) < self._calib_cfg.frames:
            return
        values = np.array([c.hip_rel for c in self._calib])
        if (
            float(np.median(values)) >= self._calib_cfg.min_hip_rel
            and float(np.std(values)) <= self._calib_cfg.max_hip_rel_std
        ):
            self.standing = StandingReference.from_frames(self._calib)
            self._to_standing(f)

    def _on_standing(self, f: FrameFeatures, p: float) -> None:
        assert self.standing is not None
        if p < self._cfg.stand_return:
            self._armed = True
            self._buffer = [f]
            if p < self._calib_cfg.baseline_update_max_progress:  # clearly upright
                self.standing = self.standing.blended(f, self._calib_cfg.baseline_update_alpha)
        else:
            self._buffer.append(f)
            if f.t - self._buffer[0].t > self._cfg.max_duration_s:
                self._buffer = [f]  # hovering half-bent for a long time: restart the window

        if self._armed and p > self._cfg.enter_descent:
            self.phase = Phase.DESCENDING
            self._max_progress = p
            self._rep_reference = self.standing  # snapshot: frozen for the whole rep
            self._rep_view = f.view

    def _on_active(self, f: FrameFeatures, p: float) -> Rep | None:
        cfg = self._cfg
        self._buffer.append(f)
        self._max_progress = max(self._max_progress, p)

        if f.t - self._buffer[0].t > cfg.max_duration_s:
            self._abort()
            return None
        if p < cfg.stand_return:
            return self._finish(f)

        reached = self._max_progress >= cfg.min_depth_progress
        drop = self._max_progress - p  # how far back up from the lowest point
        if self.phase is Phase.DESCENDING and reached and drop >= cfg.bottom_hysteresis:
            self.phase = Phase.BOTTOM
        if self.phase is Phase.BOTTOM and drop >= cfg.ascent_hysteresis:
            self.phase = Phase.ASCENDING
        elif self.phase is Phase.ASCENDING and drop < cfg.bottom_hysteresis:
            self.phase = Phase.BOTTOM  # went back down (pause or bounce at the bottom)
        return None

    def _finish(self, f: FrameFeatures) -> Rep | None:
        frames = tuple(self._buffer)
        reached = self._max_progress >= self._cfg.min_depth_progress
        reference = self._rep_reference or self.standing
        view = self._rep_view
        self._to_standing(f)

        duration = frames[-1].t - frames[0].t
        if not reached or not (self._cfg.min_duration_s <= duration <= self._cfg.max_duration_s):
            return None
        assert reference is not None and self.standing is not None
        self.count += 1
        return Rep(
            index=self.count,
            frames=frames,
            reference=reference,
            standing_hip_rel=self.standing.hip_rel,
            view=view,
        )

    def _to_standing(self, f: FrameFeatures) -> None:
        self.phase = Phase.STANDING
        self._armed = True
        self._buffer = [f]
        self._max_progress = 0.0
        self._rep_reference = None
        self._rep_view = None

    def _abort(self) -> None:
        """Drop the rep in progress; wait for a clean standing frame before the next one."""
        self.phase = Phase.STANDING
        self._armed = False
        self._buffer = []
        self._max_progress = 0.0
        self._rep_reference = None
        self._rep_view = None
