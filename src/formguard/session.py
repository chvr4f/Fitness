"""Session bookkeeping and CSV logging of per-rep results.

Only derived numbers are stored (keypoint features, labels, scores): never images or video.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO

from formguard.reps import Rep
from formguard.rules import CheckResult, FormLabel, RepAssessment
from formguard.scoring import session_score


@dataclass(frozen=True)
class RepResult:
    rep: Rep
    assessment: RepAssessment
    score: float

    @property
    def labels(self) -> tuple[FormLabel, ...]:
        return self.assessment.labels


class Session:
    """All reps of one session (from start or the last reset)."""

    def __init__(self) -> None:
        self.results: list[RepResult] = []

    def reset(self) -> None:
        self.results.clear()

    def add(self, result: RepResult) -> None:
        self.results.append(result)

    @property
    def rep_count(self) -> int:
        return len(self.results)

    @property
    def score(self) -> float | None:
        return session_score([r.score for r in self.results])


CSV_FIELDS = (
    "rep",
    "start_s",
    "end_s",
    "duration_s",
    "view",
    "min_hip_rel",
    "max_trunk_lean_deg",
    "min_knee_ankle_ratio",
    "max_heel_rise",
    "depth",
    "forward_lean",
    "knee_valgus",
    "heel_lift",
    "labels",
    "feedback",
    "score",
)


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if math.isfinite(value) else ""


def rep_row(result: RepResult) -> dict[str, str]:
    """Flatten a rep result into one CSV row."""
    a, rep = result.assessment, result.rep

    def check(label: FormLabel) -> CheckResult:
        return a.check(label)

    return {
        "rep": str(rep.index),
        "start_s": _fmt(rep.start_t, 2),
        "end_s": _fmt(rep.end_t, 2),
        "duration_s": _fmt(rep.duration_s, 2),
        "view": rep.view.value if rep.view else "",
        "min_hip_rel": _fmt(check(FormLabel.INSUFFICIENT_DEPTH).value),
        "max_trunk_lean_deg": _fmt(check(FormLabel.EXCESSIVE_FORWARD_LEAN).value, 1),
        "min_knee_ankle_ratio": _fmt(check(FormLabel.KNEE_VALGUS).value),
        "max_heel_rise": _fmt(check(FormLabel.HEEL_LIFT).value),
        "depth": check(FormLabel.INSUFFICIENT_DEPTH).status.value,
        "forward_lean": check(FormLabel.EXCESSIVE_FORWARD_LEAN).status.value,
        "knee_valgus": check(FormLabel.KNEE_VALGUS).status.value,
        "heel_lift": check(FormLabel.HEEL_LIFT).status.value,
        "labels": ";".join(label.value for label in a.labels),
        "feedback": " | ".join(a.feedback),
        "score": _fmt(result.score, 1),
    }


class CsvRepLogger:
    """Appends one row per rep to ``<dir>/<timestamp>_reps_log.csv``.

    The file is created on the first rep, so sessions without reps leave no empty files.
    Each row is flushed immediately, so a crash never loses logged reps.
    """

    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self.path: Path | None = None
        self._fh: IO[str] | None = None
        self._writer: csv.DictWriter[str] | None = None

    def log(self, result: RepResult) -> Path:
        if self._writer is None or self._fh is None:
            self._open()
        assert self._writer is not None and self._fh is not None and self.path is not None
        self._writer.writerow(rep_row(result))
        self._fh.flush()
        return self.path

    def new_session(self) -> None:
        """Close the current file; the next rep starts a new one."""
        self.close()
        self.path = None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self._fh = None
        self._writer = None

    def _open(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._dir / f"{stamp}_reps_log.csv"
        suffix = 1
        while path.exists():  # two sessions in the same second
            path = self._dir / f"{stamp}_{suffix}_reps_log.csv"
            suffix += 1
        self.path = path
        self._fh = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
