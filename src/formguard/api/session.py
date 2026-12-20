"""One set of one athlete in the web app: pictures in, messages for the page out.

It wires the shared pipeline and voice coach together as the OpenCV demo does, without any
network code, so it can be tested without a server.
"""

from __future__ import annotations

import math
import struct
from collections import Counter
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from formguard.api.config import WebConfig
from formguard.api.messages import (
    ChecksMessage,
    CueMessage,
    FrameMessage,
    MistakeMessage,
    RepMessage,
    SummaryMessage,
    number,
)
from formguard.coach import URGENT, Coach, Cue, CueKind, body_visible
from formguard.config import FormGuardConfig
from formguard.pipeline import FormGuardPipeline, FrameResult
from formguard.pose import Detection, PoseEstimator
from formguard.reps import ACTIVE_PHASES
from formguard.rules import FormLabel
from formguard.session import RepResult

TIME_HEADER = struct.Struct("<d")
#: Time between the last picture before a pause and the first one after it.
RESUME_STEP_S = 1.0 / 30.0


class BadFrame(ValueError):
    """The page sent something that is not a picture."""


def decode_frame(data: bytes) -> tuple[float, NDArray[np.uint8]]:
    """Split a binary message into the page's clock time and the BGR picture."""
    if len(data) <= TIME_HEADER.size:
        raise BadFrame("empty picture")
    (t,) = TIME_HEADER.unpack_from(data)
    if not math.isfinite(t):
        raise BadFrame("invalid picture time")
    encoded = np.frombuffer(data, dtype=np.uint8, offset=TIME_HEADER.size)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise BadFrame("unreadable picture")
    return t, np.asarray(image, dtype=np.uint8)


class LiveSession:
    """Analyses one set, from "get ready" to the summary."""

    def __init__(
        self,
        cfg: FormGuardConfig,
        web: WebConfig,
        estimator: PoseEstimator | None,
        exercise: str,
        goal: int | None = None,
    ) -> None:
        self._pipeline = FormGuardPipeline(cfg, estimator, exercise)
        self._exercise = self._pipeline.exercise
        self._coach = Coach(cfg.coach, self._exercise, goal)
        self._web = web
        self._goal = goal
        self._t = -math.inf  # session time of the last picture
        self._offset = 0.0  # page clock -> session time
        self._resumed = False
        self._set_ended = False
        self._last_rep_t = math.nan

    # ------------------------------------------------------------------ input

    def process_jpeg(self, data: bytes) -> FrameMessage:
        """Analyse one binary message of the page (raises :class:`BadFrame`)."""
        page_t, image = decode_frame(data)
        height, width = image.shape[:2]
        result = self._pipeline.process_frame(image, self._session_time(page_t))
        return self._message(result, width, height)

    def process_detections(
        self, detections: Sequence[Detection], page_t: float, width: int, height: int
    ) -> FrameMessage:
        """Same as :meth:`process_jpeg` after the pose model (for tests with synthetic poses)."""
        result = self._pipeline.process_detections(detections, self._session_time(page_t))
        return self._message(result, width, height)

    def resume(self) -> None:
        """The page was paused: drop a half-finished rep and do not count the time in between."""
        self._pipeline.interrupt()
        self._resumed = True

    @property
    def finished(self) -> bool:
        """The set is over without anyone touching the computer: the goal is reached, or the
        athlete has stopped."""
        if self._set_ended:
            return True
        if self._goal is None or self._pipeline.session.rep_count < self._goal:
            return False
        resting = not self._pipeline.counter.in_rep
        return resting and self._t - self._last_rep_t >= self._web.finish_delay_s

    # ------------------------------------------------------------------ output

    def summary(self) -> SummaryMessage:
        session = self._pipeline.session
        counts = Counter(
            label for r in session.results for label in r.labels if label is not FormLabel.CORRECT
        )
        mistake: MistakeMessage | None = None
        if counts:
            label, count = counts.most_common(1)[0]
            tip = self._web.exercises[self._exercise.name].tips[label.value]
            mistake = {"label": label.value, "count": count, "title": tip.title, "text": tip.text}
        return {
            "type": "summary",
            "exercise": self._exercise.name,
            "goal": self._goal,
            "reps": [self._rep(i, r) for i, r in enumerate(session.results, start=1)],
            "average": round(session.score) if session.score is not None else None,
            "mistake": mistake,
            "spoken": self._coach.set_summary(session.results) if session.results else None,
        }

    def _message(self, result: FrameResult, width: int, height: int) -> FrameMessage:
        session = self._pipeline.session
        cues = self._coach.update(result, session)
        if result.completed is not None:
            self._last_rep_t = result.t
        if any(cue.kind is CueKind.SUMMARY for cue in cues):
            self._set_ended = True  # the summary message carries the sentence
        marks = self._exercise.skeleton.highlight(result.live, result.phase in ACTIVE_PHASES)
        warnings = sorted(result.live.warnings)
        return {
            "type": "frame",
            "keypoints": _relative(result.keypoints, width, height),
            "bad": sorted(marks.bad),
            "good": sorted(marks.good),
            "badJoints": sorted(marks.bad_joints),
            "person": result.person_found,
            "checks": self._checks(result),
            "ready": result.calibration >= 1.0,
            "depth": number(result.progress / result.depth_target),
            "warning": self._exercise.feedback[warnings[0]] if warnings else None,
            "count": session.rep_count,
            "average": round(session.score) if session.score is not None else None,
            "rep": self._rep(session.rep_count, result.completed) if result.completed else None,
            "cues": [_cue(c) for c in cues if c.kind is not CueKind.SUMMARY],
            "inferenceMs": number(result.inference_ms, 1),
        }

    def _checks(self, result: FrameResult) -> ChecksMessage:
        """The steps of the "Get ready" screen; each one needs the one before it."""
        body = result.keypoints is not None and body_visible(result.keypoints)
        view = body and result.view in self._exercise.views
        return {"body": body, "view": view, "still": view and result.calibration >= 1.0}

    def _rep(self, index: int, rep: RepResult) -> RepMessage:
        main = self._exercise.main_fault(rep.assessment)
        others = [x for x in rep.labels if x not in (main, FormLabel.CORRECT)]
        faults = [main, *others] if main is not None else []
        return {
            "index": index,
            "score": round(rep.score),
            "faults": [label.value for label in faults],
            "feedback": self._exercise.feedback[main or FormLabel.CORRECT],
        }

    def _session_time(self, page_t: float) -> float:
        """Session time of a picture: the page's clock without pauses, never running backwards."""
        if self._resumed:
            self._resumed = False
            if math.isfinite(self._t):
                self._offset = self._t + RESUME_STEP_S - page_t
        self._t = max(self._t, page_t + self._offset)
        return self._t


def _cue(cue: Cue) -> CueMessage:
    return {
        "kind": cue.kind.value,
        "text": cue.text,
        "priority": cue.priority,
        "interrupts": cue.interrupts,
        "urgent": cue.kind in URGENT,
    }


def _relative(
    keypoints: NDArray[np.float64] | None, width: int, height: int
) -> list[tuple[float, float] | None] | None:
    if keypoints is None:
        return None
    return [
        (round(float(x) / width, 4), round(float(y) / height, 4))
        if math.isfinite(x) and math.isfinite(y)
        else None
        for x, y in keypoints
    ]
