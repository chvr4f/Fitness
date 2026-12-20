"""Rep segmentation: a hysteresis state machine on a normalised depth signal.

Each exercise gives every frame one *rep signal* that is high at the top of the movement and 0 at
the target depth (``hip_rel``, squats) or low there (``shoulder_height``, push-ups). The counter
normalises it to the athlete's own rest pose (calibrated at the start, slowly updated between
reps)::

    progress = 1 - signal / rest_signal      # 0 at the top, 1 at the target depth

so the same thresholds work for any body size, camera distance and view.

A rep normally ends back at the top. Tired athletes often do not come all the way up, so with
``partial_return`` < 1 a rep also ends once they have risen that share of the way and then pause
(``settle_s``) or go down again. That turning point becomes the new top.

States::

    CALIBRATING -> TOP -> DESCENDING -> BOTTOM -> ASCENDING -> TOP (rep counted)

A rep is counted only if it went deep enough (``min_depth_progress``), lasted a plausible time
and returned to the top. Half movements, keypoint jitter and lost tracking do not count.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from formguard.config import CalibrationConfig, RepConfig
from formguard.features import View

FloatArray = NDArray[np.float64]
NAN = float("nan")


class RepFrame(Protocol):
    """What the rep counter needs from one frame's features (a frozen dataclass)."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]

    @property
    def t(self) -> float: ...

    @property
    def view(self) -> View | None: ...

    @property
    def rep_signal(self) -> float:
        """High at the top, 0 at the target depth, NaN when it cannot be measured."""
        ...


F = TypeVar("F", bound=RepFrame)


class Phase(StrEnum):
    CALIBRATING = "calibrating"
    TOP = "top"  # standing (squat) / arms straight (push-up), between reps
    DESCENDING = "descending"
    BOTTOM = "bottom"
    ASCENDING = "ascending"


ACTIVE_PHASES = frozenset({Phase.DESCENDING, Phase.BOTTOM, Phase.ASCENDING})


def depth_progress(signal: float | FloatArray, rest_signal: float) -> float | FloatArray:
    """0 at the top, 1 at the target depth, > 1 deeper."""
    return 1.0 - signal / rest_signal


def _nanmedian(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else NAN


def _measured_fields(frame: RepFrame) -> list[str]:
    """Names of the frame's float measurements (everything numeric except the timestamp)."""
    return [
        f.name
        for f in dataclasses.fields(frame)
        if f.name != "t" and isinstance(getattr(frame, f.name), float)
    ]


def rest_pose(frames: Sequence[F]) -> F:
    """Representative rest frame: each measurement is the median over ``frames`` (NaN ignored).

    This is the reference that rules compare against, e.g. the standing ankle height for
    heel-lift detection. Non-numeric fields (view, side) are taken from the last frame.
    """
    last = frames[-1]
    medians = {
        name: _nanmedian(getattr(f, name) for f in frames) for name in _measured_fields(last)
    }
    return dataclasses.replace(last, **medians)


def blend_pose(reference: F, f: F, alpha: float) -> F:
    """Exponential update of ``reference`` towards frame ``f`` (NaN values are ignored)."""

    def mix(old: float, new: float) -> float:
        if not math.isfinite(new):
            return old
        if not math.isfinite(old):
            return new
        return old + alpha * (new - old)

    changes = {
        name: mix(getattr(reference, name), getattr(f, name)) for name in _measured_fields(f)
    }
    return dataclasses.replace(reference, **changes)


@dataclass(frozen=True)
class Rep(Generic[F]):
    """One completed repetition and its per-frame features."""

    index: int  # 1-based rep number within the session
    frames: tuple[F, ...]
    reference: F  # rest pose when this rep started (frozen for the whole rep)
    lead_in: tuple[F, ...]  # frames at the top just before the rep started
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
        """Per-frame values of one feature, e.g. ``rep.series("hip_rel")``."""
        return np.array([getattr(f, name) for f in self.frames], dtype=np.float64)

    def progress(self) -> FloatArray:
        return np.asarray(depth_progress(self.series("rep_signal"), self.reference.rep_signal))

    @property
    def bottom_t(self) -> float:
        prog = self.progress()
        if not np.any(np.isfinite(prog)):
            return NAN
        return self.frames[int(np.nanargmax(prog))].t


class RepCounter(Generic[F]):
    """Counts reps from a stream of per-frame features of any exercise."""

    def __init__(self, reps_cfg: RepConfig, calib_cfg: CalibrationConfig) -> None:
        self._cfg = reps_cfg
        self._calib_cfg = calib_cfg
        self.reset()

    def reset(self) -> None:
        """Forget everything, including the rest-pose calibration."""
        self.phase = Phase.CALIBRATING
        self.count = 0
        self.rest: F | None = None
        self.last_progress = NAN
        self._calib: list[F] = []
        self._buffer: list[F] = []
        self._top: list[F] = []  # frames at the top since the last rep (the next rep's lead-in)
        self._lead_in: tuple[F, ...] = ()
        self._max_progress = 0.0
        self._missing = 0
        self._armed = False  # a new rep may start only after a clean frame at the top
        self._rep_reference: F | None = None
        self._rep_view: View | None = None
        self._turn = (math.inf, 0)  # highest point since the bottom: (progress, buffer index)

    @property
    def calibrated(self) -> bool:
        return self.rest is not None

    @property
    def in_rep(self) -> bool:
        return self.phase in ACTIVE_PHASES

    @property
    def current_reference(self) -> F | None:
        """Reference for the rep in progress (falls back to the session rest pose)."""
        return self._rep_reference if self.in_rep else self.rest

    @property
    def calibration_fraction(self) -> float:
        """Share of the rest-pose frames collected. It reaches 1 only once calibrated: an athlete
        who keeps moving fills the window without ever holding still."""
        if self.calibrated:
            return 1.0
        return min(len(self._calib), self._calib_cfg.frames - 1) / self._calib_cfg.frames

    def calibrate(self, reference: F) -> None:
        """Set the rest pose directly (offline use, where it is estimated from a whole video).

        The next rep starts only after a clean frame at the top, as after a tracking loss.
        """
        self.rest = reference
        self._abort()

    def interrupt(self) -> None:
        """The video stopped for a while (pause): drop a rep in progress, keep the rest pose."""
        self._calib.clear()
        self.last_progress = NAN
        if self.calibrated:
            self._abort()

    def progress(self, signal: float) -> float:
        if self.rest is None or not math.isfinite(signal):
            return NAN
        return float(depth_progress(signal, self.rest.rep_signal))

    def update(self, f: F | None) -> Rep[F] | None:
        """Feed one frame (``None`` = athlete not detected). Returns a Rep when one completes."""
        if f is None or not math.isfinite(f.rep_signal):
            self._on_missing()
            return None
        self._missing = 0

        if self.phase is Phase.CALIBRATING:
            self._calibrate(f)
            return None

        p = self.progress(f.rep_signal)
        self.last_progress = p
        if self.phase is Phase.TOP:
            self._on_top(f, p)
            return None
        return self._on_active(f, p)

    # ------------------------------------------------------------------ state handlers

    def _on_missing(self) -> None:
        self._missing += 1
        self.last_progress = NAN
        self._calib.clear()
        if self.phase is Phase.CALIBRATING:
            return
        if self._missing > self._cfg.max_missing_frames:
            # Lost for too long (mid-rep or at the top): the athlete may come back in the
            # middle of a rep, so wait for a clean frame at the top before the next rep.
            self._abort()

    def _calibrate(self, f: F) -> bool:
        """Collect frames; once the athlete has held still at a top position, use it as rest."""
        self._calib.append(f)
        self._calib = self._calib[-self._calib_cfg.frames :]
        if len(self._calib) < self._calib_cfg.frames:
            return False
        values = np.array([c.rep_signal for c in self._calib])
        if (
            float(np.median(values)) < self._calib_cfg.min_signal
            or float(np.std(values)) > self._calib_cfg.max_signal_std
        ):
            return False
        self.rest = rest_pose(self._calib)
        self._to_top(f)
        return True

    def _on_top(self, f: F, p: float) -> None:
        assert self.rest is not None
        cfg = self._cfg
        if p < cfg.top_return:
            self._calib.clear()
        elif self._calib_cfg.recalibrate and self._calibrate(f):
            return  # holding still somewhere else: the athlete or the camera has moved

        if p < cfg.top_return:
            self._armed = True
            self._buffer = [f]
            self._top.append(f)
            while self._top and f.t - self._top[0].t > cfg.max_duration_s:
                self._top.pop(0)
            if p < self._calib_cfg.baseline_update_max_progress:  # clearly at the top
                self.rest = blend_pose(self.rest, f, self._calib_cfg.baseline_update_alpha)
        else:
            self._buffer.append(f)
            if f.t - self._buffer[0].t > cfg.max_duration_s:
                self._buffer = [f]  # hovering half-way for a long time: restart the window

        if self._armed and p > cfg.enter_descent:
            self.phase = Phase.DESCENDING
            self._max_progress = p
            self._rep_reference = self.rest  # snapshot: frozen for the whole rep
            self._rep_view = f.view
            self._lead_in = tuple(self._top)

    def _on_active(self, f: F, p: float) -> Rep[F] | None:
        cfg = self._cfg
        self._buffer.append(f)
        self._max_progress = max(self._max_progress, p)

        if f.t - self._buffer[0].t > cfg.max_duration_s:
            self._abort()
            return None
        if p < cfg.top_return:
            return self._finish(f)

        reached = self._max_progress >= cfg.min_depth_progress
        drop = self._max_progress - p  # how far back up from the lowest point
        if self.phase is Phase.DESCENDING and reached and drop >= cfg.bottom_hysteresis:
            self.phase = Phase.BOTTOM
        if self.phase is Phase.BOTTOM and drop >= cfg.ascent_hysteresis:
            self.phase = Phase.ASCENDING
        elif self.phase is Phase.ASCENDING and drop < cfg.bottom_hysteresis:
            self.phase = Phase.BOTTOM  # went back down (pause or bounce at the bottom)

        if self.phase is not Phase.ASCENDING:
            self._turn = (math.inf, 0)
        elif p <= self._turn[0]:
            self._turn = (p, len(self._buffer) - 1)
        elif cfg.partial_return < 1.0:
            highest, index = self._turn
            risen = self._max_progress - highest >= cfg.partial_return * self._max_progress
            going_down = p - highest >= cfg.ascent_hysteresis
            resting = f.t - self._buffer[index].t >= cfg.settle_s
            if risen and (going_down or resting):
                return self._finish_at_turn(index)
        return None

    def _finish_at_turn(self, index: int) -> Rep[F] | None:
        """End the rep at the highest point reached, which becomes the new top."""
        later = self._buffer[index + 1 :]
        self._buffer = self._buffer[: index + 1]
        top = [*self._buffer[-2:], *later[:1]]
        rep = self._finish(self._buffer[-1])
        self.rest = rest_pose(top)
        for frame in later:  # already part of the next rep (too short to complete one)
            self.update(frame)
        return rep

    def _finish(self, f: F) -> Rep[F] | None:
        frames = tuple(self._buffer)
        reached = self._max_progress >= self._cfg.min_depth_progress
        reference = self._rep_reference or self.rest
        view, lead_in = self._rep_view, self._lead_in
        self._to_top(f)

        duration = frames[-1].t - frames[0].t
        if not reached or not (self._cfg.min_duration_s <= duration <= self._cfg.max_duration_s):
            return None
        assert reference is not None
        self.count += 1
        return Rep(index=self.count, frames=frames, reference=reference, lead_in=lead_in, view=view)

    def _to_top(self, f: F) -> None:
        self.phase = Phase.TOP
        self._armed = True
        self._buffer = [f]
        self._top = [f]
        self._calib.clear()
        self._clear_rep()

    def _abort(self) -> None:
        """Drop the rep in progress; wait for a clean frame at the top before the next one."""
        self.phase = Phase.TOP
        self._armed = False
        self._buffer = []
        self._top = []
        self._clear_rep()

    def _clear_rep(self) -> None:
        self._max_progress = 0.0
        self._rep_reference = None
        self._rep_view = None
        self._lead_in = ()
        self._turn = (math.inf, 0)
