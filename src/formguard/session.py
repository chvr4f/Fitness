"""Session bookkeeping and CSV logging of per-rep results.

Only derived numbers are stored (keypoint features, labels, scores): never images or video.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from formguard.reps import Rep
from formguard.rules import FormLabel, RepAssessment
from formguard.scoring import session_score


@dataclass(frozen=True)
class RepResult:
    exercise: str
    rep: Rep[Any]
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


@dataclass(frozen=True)
class MetricColumn:
    """CSV columns of one form check: its measured value and its pass / fail / n/a status."""

    label: FormLabel
    value: str  # e.g. "min_hip_rel"
    status: str  # e.g. "depth"
    digits: int = 3


BASE_FIELDS = ("rep", "exercise", "start_s", "end_s", "duration_s", "view")
SUMMARY_FIELDS = ("labels", "feedback", "score")


def csv_fields(columns: Sequence[MetricColumn]) -> tuple[str, ...]:
    """Header of a reps log: base fields, check values, check statuses, summary."""
    values = tuple(c.value for c in columns)
    statuses = tuple(c.status for c in columns)
    return (*BASE_FIELDS, *values, *statuses, *SUMMARY_FIELDS)


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if math.isfinite(value) else ""


def rep_row(result: RepResult, columns: Sequence[MetricColumn]) -> dict[str, str]:
    """Flatten a rep result into one CSV row."""
    a, rep = result.assessment, result.rep
    row = {
        "rep": str(rep.index),
        "exercise": result.exercise,
        "start_s": _fmt(rep.start_t, 2),
        "end_s": _fmt(rep.end_t, 2),
        "duration_s": _fmt(rep.duration_s, 2),
        "view": rep.view.value if rep.view else "",
    }
    for c in columns:
        check = a.check(c.label)
        row[c.value] = _fmt(check.value, c.digits)
        row[c.status] = check.status.value
    row["labels"] = ";".join(label.value for label in a.labels)
    row["feedback"] = " | ".join(a.feedback)
    row["score"] = _fmt(result.score, 1)
    return row


class CsvRepLogger:
    """Appends one row per rep to ``<dir>/<timestamp>_<exercise>_reps_log.csv``.

    The file is created on the first rep, so sessions without reps leave no empty files, and a
    new file starts whenever the exercise changes (the columns differ per exercise).
    Each row is flushed immediately, so a crash never loses logged reps.
    """

    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self.path: Path | None = None
        self._exercise: str | None = None
        self._fh: IO[str] | None = None
        self._writer: csv.DictWriter[str] | None = None

    def log(self, result: RepResult, columns: Sequence[MetricColumn]) -> Path:
        """Write one rep; ``columns`` are the exercise's check columns."""
        if self._writer is None or result.exercise != self._exercise:
            self.new_session()
            self._open(result.exercise, columns)
        assert self._writer is not None and self._fh is not None and self.path is not None
        self._writer.writerow(rep_row(result, columns))
        self._fh.flush()
        return self.path

    def new_session(self) -> None:
        """Close the current file; the next rep starts a new one."""
        self.close()
        self.path = None
        self._exercise = None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self._fh = None
        self._writer = None

    def _open(self, exercise: str, columns: Sequence[MetricColumn]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._dir / f"{stamp}_{exercise}_reps_log.csv"
        suffix = 1
        while path.exists():  # two sessions in the same second
            path = self._dir / f"{stamp}_{exercise}_{suffix}_reps_log.csv"
            suffix += 1
        self.path = path
        self._exercise = exercise
        self._fh = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=csv_fields(columns))
        self._writer.writeheader()
