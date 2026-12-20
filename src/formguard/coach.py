"""Voice coach: turns the pipeline's per-frame results into short spoken cues.

What it says (all wording in ``configs/formguard.yaml``, section ``coach``):

* the exercise and how to stand when a session starts;
* setup guidance while nobody is exercising: step into view, step back so the whole body is
  visible, turn sideways (push-ups), get into the start position; "Ready. Go!" once the start
  pose is calibrated;
* the rep count as each rep finishes, with the most important correction for that rep
  ("3. Go lower."), or praise after a fixed fault or a streak of good reps;
* a short cue when a fault lasts during a rep ("Hips up");
* a summary when the set ends (no rep for ``set_end_s``);
* with a rep goal: "Goal reached!", or how many reps are left when the athlete rests before it.

It does not nag: a setup problem must last ``setup_delay_s`` before it is mentioned, the same
cue is not repeated within ``repeat_s``, and there is at most one live cue per rep.

This module only decides *what* to say, from the same results the overlay draws;
:mod:`formguard.speech` says it without blocking the video loop. Cues are plain data, so other
front ends (the web app) can speak or show them too. Coaching cues only, not medical advice.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formguard.config import CoachConfig, CoachPhrases, ConfigError
from formguard.exercises import Exercise
from formguard.features import View
from formguard.keypoints import KP
from formguard.pipeline import FrameResult
from formguard.reps import ACTIVE_PHASES
from formguard.rules import FormLabel
from formguard.session import RepResult, Session

FloatArray = NDArray[np.float64]

#: Joints that must be visible on at least one side of the body to judge either exercise.
BODY_SIDES: tuple[tuple[int, ...], ...] = (
    (KP.L_SHOULDER, KP.L_HIP, KP.L_KNEE, KP.L_ANKLE),
    (KP.R_SHOULDER, KP.R_HIP, KP.R_KNEE, KP.R_ANKLE),
)
#: Calibration that has not advanced for this long counts as "not in the start position".
CALIBRATION_STALL_S = 0.5
#: Phrase keys every exercise needs besides one per form label.
EXERCISE_PHRASES = ("start", "get_in_position")


class CueKind(StrEnum):
    START = "start"  # exercise announcement
    SETUP = "setup"  # how to get into a position that can be analysed
    READY = "ready"  # calibrated: start exercising
    REP = "rep"  # rep count, with a correction or praise
    LIVE = "live"  # correction during a rep
    TO_GO = "to_go"  # resting before the rep goal: reps left
    SUMMARY = "summary"  # end of set


#: Higher wins when cues compete for the speaker.
PRIORITY: Mapping[CueKind, int] = {
    CueKind.SETUP: 1,
    CueKind.START: 2,
    CueKind.TO_GO: 2,
    CueKind.READY: 3,
    CueKind.SUMMARY: 3,
    CueKind.LIVE: 4,
    CueKind.REP: 5,
}
#: Cues that are useless when late (dropped by the speaker after ``max_delay_s``).
URGENT = frozenset({CueKind.REP, CueKind.LIVE})


@dataclass(frozen=True)
class Cue:
    kind: CueKind
    text: str
    t: float  # pipeline time when the cue was decided

    @property
    def priority(self) -> int:
        return PRIORITY[self.kind]

    @property
    def interrupts(self) -> bool:
        """A rep count cuts off whatever is being said: the count must be on time. So does "Go!",
        because the setup talk before it is no longer needed."""
        return self.kind in (CueKind.REP, CueKind.READY)


def exercise_phrases(phrases: CoachPhrases, exercise: Exercise[Any]) -> Mapping[str, str]:
    """The phrases of one exercise, checked to cover all its form labels (and nothing else)."""
    have = phrases.exercises.get(exercise.name, {})
    labels = [label.value for label in exercise.feedback if label is not FormLabel.CORRECT]
    required = {*EXERCISE_PHRASES, *labels}
    missing, unknown = sorted(required - set(have)), sorted(set(have) - required)
    if missing or unknown:
        raise ConfigError(
            f"coach.phrases.exercises.{exercise.name}: missing {missing}, unknown {unknown}"
        )
    return have


def body_visible(keypoints: FloatArray) -> bool:
    """Shoulder, hip, knee and ankle of at least one side are tracked."""
    return any(bool(np.all(np.isfinite(keypoints[list(side)]))) for side in BODY_SIDES)


def rep_words(n: int) -> str:
    return f"{n} rep" if n == 1 else f"{n} reps"


class Coach:
    """Decides what to say, frame by frame. Call :meth:`update` once per pipeline result.

    ``goal`` is an optional number of reps for the session.
    """

    def __init__(self, cfg: CoachConfig, exercise: Exercise[Any], goal: int | None = None) -> None:
        self._cfg = cfg
        self._goal = goal
        self.set_exercise(exercise)

    def set_exercise(self, exercise: Exercise[Any]) -> None:
        """Switch exercise: starts over and announces the new exercise."""
        self._exercise = exercise
        self._phrases = exercise_phrases(self._cfg.phrases, exercise)
        self.reset()

    def reset(self) -> None:
        """Forget everything (new session); the exercise is announced again."""
        self._announced = False
        self._last_said: dict[str, float] = {}  # cue key -> time it was last said
        self._problem: str | None = None
        self._problem_since = math.nan
        self._calibrated = False
        self._calibration_best = 0.0
        self._calibration_moved_t = math.nan
        self._warning_since: dict[FormLabel, float] = {}
        self._live_said_this_rep = False
        self._set_start = 0  # index of the current set's first rep in the session
        self._last_rep_t = math.nan
        self._said_to_go = False  # since the last rep
        self._previous_fault: FormLabel | None = None
        self._good_streak = 0

    # ------------------------------------------------------------------ main entry

    def update(self, result: FrameResult, session: Session) -> list[Cue]:
        """Cues to say after this frame (usually none)."""
        t = result.t
        cues: list[Cue] = []
        if not self._announced:
            self._announced = True
            self._calibration_moved_t = t
            cues.append(Cue(CueKind.START, self._phrases["start"], t))
        if session.rep_count < self._set_start:  # the session was reset under us
            self._set_start = 0
        if result.completed is not None:
            cues.append(self._rep_cue(result.completed, session.rep_count, t))
        else:
            live = self._live_cue(result, t)
            if live is not None:
                cues.append(live)
        for cue in (self._ready_cue(result, t), self._setup_cue(result, t)):
            if cue is not None:
                cues.append(cue)
        summary = self._summary_cue(result, session, t)
        if summary is not None:
            cues.append(summary)
        return cues

    # ------------------------------------------------------------------ cues

    def _rep_cue(self, rep: RepResult, count: int, t: float) -> Cue:
        cfg, phrases = self._cfg, self._cfg.phrases
        self._last_rep_t = t
        self._said_to_go = False
        self._live_said_this_rep = False
        self._warning_since.clear()
        parts = [f"{count}."]
        fault = self._exercise.main_fault(rep.assessment)
        if fault is None:
            self._good_streak += 1
            if self._previous_fault is not None:
                parts.append(phrases.better)
            elif cfg.praise_streak and self._good_streak % cfg.praise_streak == 0:
                parts.append(phrases.great_form)
        else:
            self._good_streak = 0
            if self._take(f"fault.{fault.value}", t):
                parts.append(self._phrases[fault.value])
        self._previous_fault = fault
        if count == self._goal:
            parts = [f"{count}.", phrases.goal_reached]
        return Cue(CueKind.REP, " ".join(parts), t)

    def _live_cue(self, result: FrameResult, t: float) -> Cue | None:
        if result.phase not in ACTIVE_PHASES:
            self._warning_since.clear()
            self._live_said_this_rep = False
            return None
        warnings = result.live.warnings
        for label in [w for w in self._warning_since if w not in warnings]:
            del self._warning_since[label]
        for label in warnings:
            self._warning_since.setdefault(label, t)
        if self._live_said_this_rep:
            return None
        due = [
            (since, label)
            for label, since in self._warning_since.items()
            if t - since >= self._cfg.live_min_s
        ]
        if not due:
            return None
        label = min(due)[1]  # the warning that has lasted longest
        if not self._take(f"fault.{label.value}", t):
            return None
        self._live_said_this_rep = True
        return Cue(CueKind.LIVE, self._phrases[label.value], t)

    def _ready_cue(self, result: FrameResult, t: float) -> Cue | None:
        calibrated = result.calibration >= 1.0
        just_calibrated = calibrated and not self._calibrated
        self._calibrated = calibrated
        if not just_calibrated:
            return None
        self._problem, self._problem_since = None, math.nan
        return Cue(CueKind.READY, self._cfg.phrases.ready, t)

    def _setup_cue(self, result: FrameResult, t: float) -> Cue | None:
        problem = self._setup_problem(result, t)
        if problem != self._problem:
            self._problem, self._problem_since = problem, t
        if problem is None or t - self._problem_since < self._cfg.setup_delay_s:
            return None
        if not self._take(f"setup.{problem}", t):
            return None
        text = self._phrases.get(problem) or getattr(self._cfg.phrases, problem)
        return Cue(CueKind.SETUP, text, t)

    def _setup_problem(self, result: FrameResult, t: float) -> str | None:
        """What stops the analysis right now (None while exercising or when all is well)."""
        if result.calibration > self._calibration_best:
            self._calibration_moved_t = t
        self._calibration_best = result.calibration
        if result.phase in ACTIVE_PHASES:
            return None
        if result.keypoints is None:
            return "no_person"
        if not body_visible(result.keypoints):
            return "step_back"
        side_only = self._exercise.views == frozenset({View.SIDE})
        if side_only and result.view is View.FRONT:
            return "turn_side"
        if result.calibration < 1.0 and t - self._calibration_moved_t >= CALIBRATION_STALL_S:
            return "get_in_position"
        return None

    def _summary_cue(self, result: FrameResult, session: Session, t: float) -> Cue | None:
        reps = session.results[self._set_start :]
        if not reps or result.phase in ACTIVE_PHASES:
            return None
        rested = t - self._last_rep_t
        if rested < self._cfg.set_end_s:
            return None
        left = max(0, (self._goal or 0) - session.rep_count)
        if left and rested < self._cfg.goal_set_end_s:
            if self._said_to_go:
                return None
            self._said_to_go = True
            text = self._cfg.phrases.to_go.format(reps=rep_words(left))
            return Cue(CueKind.TO_GO, text, t)
        self._set_start = session.rep_count
        return Cue(CueKind.SUMMARY, self.set_summary(reps), t)

    def set_summary(self, reps: Sequence[RepResult]) -> str:
        """The sentence that ends a set of at least one rep."""
        score = sum(r.score for r in reps) / len(reps)
        return self._cfg.phrases.set_done.format(reps=rep_words(len(reps)), score=round(score))

    # ------------------------------------------------------------------ helpers

    def _take(self, key: str, t: float) -> bool:
        """True (and remembered) if cue ``key`` was not said within ``repeat_s``."""
        last = self._last_said.get(key)
        if last is not None and t - last < self._cfg.repeat_s:
            return False
        self._last_said[key] = t
        return True
