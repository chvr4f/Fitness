"""OpenCV drawing of the live overlay: skeleton, stats panel, depth gauge, rep feedback.

Hershey fonts only render ASCII, so all on-screen text is kept ASCII.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from formguard.config import FormGuardConfig
from formguard.exercises import Exercise
from formguard.keypoints import SKELETON
from formguard.pipeline import FrameResult
from formguard.reps import ACTIVE_PHASES
from formguard.session import RepResult, Session

Image = NDArray[np.uint8]
Color = tuple[int, int, int]  # BGR

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE: Color = (240, 240, 240)
GREY: Color = (170, 170, 170)
GREEN: Color = (90, 205, 90)
ORANGE: Color = (40, 165, 245)
RED: Color = (70, 70, 235)
SKELETON_COLOR: Color = (250, 200, 90)
PANEL_BG: Color = (25, 25, 25)

DISCLAIMER = "Form feedback only - not a medical diagnosis"
KEY_HELP = "q quit | r reset | e exercise | v view | m mute | f fullscreen"


def score_color(score: float) -> Color:
    if score >= 80:
        return GREEN
    if score >= 50:
        return ORANGE
    return RED


def _text(
    img: Image, text: str, org: tuple[int, int], scale: float, color: Color, thick: int = 1
) -> None:
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img: Image, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.6) -> None:
    """Darken a rectangle in place (semi-transparent background for text)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    cv2.addWeighted(roi, 1.0 - alpha, np.full_like(roi, PANEL_BG), alpha, 0.0, dst=roi)


def _point(p: NDArray[np.float64]) -> tuple[int, int] | None:
    if not np.all(np.isfinite(p)):
        return None
    return int(round(float(p[0]))), int(round(float(p[1])))


class Overlay:
    """Draws the FormGuard UI onto frames. Holds only display state (last rep feedback)."""

    def __init__(self, cfg: FormGuardConfig) -> None:
        self._cfg = cfg
        self._last: RepResult | None = None

    def reset(self) -> None:
        self._last = None

    def draw(
        self,
        img: Image,
        result: FrameResult,
        session: Session,
        *,
        fps: float,
        view_mode: str,
        exercise: Exercise[Any],
        caption: str | None = None,
        muted: bool = False,
    ) -> Image:
        """Draw everything onto ``img`` in place and return it.

        ``caption`` is the voice coach's latest cue, shown as a subtitle (``muted``: not spoken).
        """
        if result.completed is not None:
            self._last = result.completed
        s = img.shape[1] / 1280.0  # scale UI with the frame width
        if result.keypoints is not None:
            self._skeleton(img, result, exercise, s)
        self._stats(img, result, session, fps, view_mode, exercise, s)
        self._depth_gauge(img, result, s)
        self._timeline(img, session, s)
        self._banner(img, result, exercise, s)
        if caption:
            self._caption(img, caption, muted, s)
        self._footer(img, s)
        return img

    # ------------------------------------------------------------------ parts

    def _skeleton(self, img: Image, result: FrameResult, exercise: Exercise[Any], s: float) -> None:
        """Exercise segments in the main colour, green at depth, red while a warning is on."""
        assert result.keypoints is not None
        kp = result.keypoints
        style = exercise.skeleton
        warnings = result.live.warnings
        at_depth = result.phase in ACTIVE_PHASES and result.live.depth_reached
        red_groups = {g for label in warnings for g in style.warnings.get(label, ())}
        red_joints = {int(j) for label in warnings for j in style.warning_joints.get(label, ())}

        def group_color(group: str) -> Color:
            if group in red_groups:
                return RED
            if at_depth and group in style.depth:
                return GREEN
            return SKELETON_COLOR if group in style.active else GREY

        thick = max(2, int(round(4 * s)))
        for a, b, group in SKELETON:
            pa, pb = _point(kp[a]), _point(kp[b])
            if pa and pb:
                cv2.line(img, pa, pb, group_color(group), thick, cv2.LINE_AA)
        radius = max(3, int(round(5 * s)))
        for idx in range(len(kp)):
            p = _point(kp[idx])
            if p is not None:
                color = RED if idx in red_joints else WHITE
                cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)

    def _stats(
        self,
        img: Image,
        result: FrameResult,
        session: Session,
        fps: float,
        view_mode: str,
        exercise: Exercise[Any],
        s: float,
    ) -> None:
        x, y0, line = int(16 * s), int(16 * s), int(34 * s)
        _panel(img, 0, 0, int(330 * s), y0 + 6 * line + int(10 * s))
        score = session.score
        view = result.view.value if result.view else "detecting"
        inf = f" | {result.inference_ms:.0f} ms" if math.isfinite(result.inference_ms) else ""
        _text(img, f"FormGuard - {exercise.title}", (x, y0 + int(24 * s)), 0.7 * s, WHITE, 2)
        _text(img, f"Reps: {session.rep_count}", (x, y0 + line + int(26 * s)), 0.9 * s, WHITE, 2)
        _text(
            img,
            f"Score: {score:.0f}" if score is not None else "Score: --",
            (x + int(150 * s), y0 + line + int(26 * s)),
            0.9 * s,
            score_color(score) if score is not None else WHITE,
            2,
        )
        _text(img, f"Phase: {result.phase.value}", (x, y0 + 3 * line), 0.6 * s, WHITE)
        _text(img, f"View: {view} ({view_mode})", (x, y0 + 4 * line), 0.6 * s, WHITE)
        _text(img, f"{fps:.0f} FPS{inf}", (x, y0 + 5 * line), 0.6 * s, GREY)

    def _depth_gauge(self, img: Image, result: FrameResult, s: float) -> None:
        h, w = img.shape[:2]
        x1, x2 = w - int(70 * s), w - int(36 * s)
        y1, y2 = int(110 * s), h - int(190 * s)
        if y2 - y1 < 40:
            return
        target = result.depth_target
        full = 1.4 * target if math.isfinite(target) else 1.25  # progress at the top of the gauge
        _panel(img, x1 - int(14 * s), y1 - int(40 * s), x2 + int(14 * s), y2 + int(12 * s))
        cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
        _text(img, "DEPTH", (x1 - int(10 * s), y1 - int(14 * s)), 0.5 * s, WHITE)
        if math.isfinite(result.progress):
            frac = min(1.0, max(0.0, result.progress / full))
            top = int(y2 - frac * (y2 - y1))
            color = GREEN if result.live.depth_reached else ORANGE
            cv2.rectangle(img, (x1 + 2, top), (x2 - 2, y2 - 2), color, -1)
        if math.isfinite(target):
            ty = int(y2 - min(1.0, max(0.0, target / full)) * (y2 - y1))
            cv2.line(img, (x1 - int(8 * s), ty), (x2 + int(8 * s), ty), WHITE, 2)

    def _timeline(self, img: Image, session: Session, s: float) -> None:
        recent = session.results[-self._cfg.ui.timeline_reps :]
        if not recent:
            return
        h = img.shape[0]
        size, gap = int(50 * s), int(6 * s)
        y2 = h - int(108 * s)
        y1 = y2 - size
        x = int(16 * s)
        _panel(img, x - gap, y1 - gap, x + len(recent) * (size + gap), y2 + gap)
        for r in recent:
            cv2.rectangle(img, (x, y1), (x + size, y2), score_color(r.score), -1)
            label = f"{r.score:.0f}"
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.6 * s, 2)
            org = (x + (size - tw) // 2, y1 + (size + th) // 2)
            _text(img, label, org, 0.6 * s, WHITE, 2)
            x += size + gap

    def _banner(self, img: Image, result: FrameResult, exercise: Exercise[Any], s: float) -> None:
        h, w = img.shape[:2]
        last = self._last
        lines: list[str]
        if last is not None and result.t - last.rep.end_t <= self._cfg.ui.feedback_seconds:
            color = score_color(last.score)
            lines = [f"Rep {last.rep.index}: {last.score:.0f}/100", *last.assessment.feedback]
        elif not result.person_found:
            color, lines = ORANGE, ["No person detected - step back so your whole body is visible"]
        elif result.calibration < 1.0:
            pct = int(100 * result.calibration)
            color, lines = ORANGE, [f"{exercise.setup_hint} - calibrating {pct}%"]
        elif result.live.warnings:
            color = RED
            lines = [exercise.feedback[label] for label in sorted(result.live.warnings)]
        else:
            return
        text = "   ".join(lines)
        y1, y2 = h - int(96 * s), h - int(40 * s)
        _panel(img, 0, y1, w, y2, alpha=0.7)
        _text(img, text, (int(16 * s), y2 - int(17 * s)), 0.8 * s, color, 2)

    def _caption(self, img: Image, caption: str, muted: bool, s: float) -> None:
        """The coach's latest cue, centred above the feedback banner."""
        h, w = img.shape[:2]
        text = f"Coach{' (muted)' if muted else ''}: {caption}"
        scale = 0.75 * s
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
        x = max(int(8 * s), (w - tw) // 2)
        y2 = h - int(104 * s)
        _panel(img, x - int(12 * s), y2 - th - int(14 * s), x + tw + int(12 * s), y2, alpha=0.75)
        _text(img, text, (x, y2 - int(9 * s)), scale, GREY if muted else WHITE, 2)

    def _footer(self, img: Image, s: float) -> None:
        h, w = img.shape[:2]
        _panel(img, 0, h - int(34 * s), w, h, alpha=0.7)
        _text(img, DISCLAIMER, (int(16 * s), h - int(11 * s)), 0.5 * s, GREY)
        (tw, _), _ = cv2.getTextSize(KEY_HELP, FONT, 0.5 * s, 1)
        _text(img, KEY_HELP, (w - tw - int(16 * s), h - int(11 * s)), 0.5 * s, GREY)
