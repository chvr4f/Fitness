from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from synth import SquatSpec, detection, pose_at, squat_session

from formguard.config import FormGuardConfig
from formguard.exercises import SquatExercise
from formguard.pipeline import FormGuardPipeline
from formguard.pose import MainPersonTracker
from formguard.rules import SQUAT_FEEDBACK, CheckResult, CheckStatus, FormLabel, RepAssessment
from formguard.scoring import check_penalty, rep_score, session_score
from formguard.session import CsvRepLogger, csv_fields


def _check(label: FormLabel, status: CheckStatus, excess: float = 0.0) -> CheckResult:
    return CheckResult(label, status, 0.0, 0.0, excess)


def test_penalty_is_graded_and_capped(cfg: FormGuardConfig) -> None:
    weights = cfg.squat.weights
    weight = weights.insufficient_depth
    lo = cfg.scoring.min_penalty_fraction
    fail = CheckStatus.FAIL
    just_failed = _check(FormLabel.INSUFFICIENT_DEPTH, fail, 0.0)
    assert check_penalty(just_failed, weights, cfg.scoring) == pytest.approx(lo * weight)
    far_failed = _check(FormLabel.INSUFFICIENT_DEPTH, fail, 5.0)
    assert check_penalty(far_failed, weights, cfg.scoring) == pytest.approx(weight)
    na = _check(FormLabel.KNEE_VALGUS, CheckStatus.NOT_APPLICABLE)
    assert check_penalty(na, weights, cfg.scoring) == 0.0


def test_rep_score_never_negative(cfg: FormGuardConfig) -> None:
    checks = tuple(
        _check(label, CheckStatus.FAIL, 10.0)
        for label in (
            FormLabel.INSUFFICIENT_DEPTH,
            FormLabel.EXCESSIVE_FORWARD_LEAN,
            FormLabel.KNEE_VALGUS,
            FormLabel.HEEL_LIFT,
        )
    )
    assessment = RepAssessment(checks, SQUAT_FEEDBACK)
    assert rep_score(assessment, cfg.squat.weights, cfg.scoring) == 0.0


def test_session_score() -> None:
    assert session_score([]) is None
    assert session_score([100.0, 50.0]) == pytest.approx(75.0)


def test_csv_log_written_per_rep(cfg: FormGuardConfig, tmp_path: Path) -> None:
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    logger = CsvRepLogger(tmp_path)
    columns = SquatExercise.csv_columns
    for t, detections in squat_session(SquatSpec(view="side", heel_rise_px=15.0), reps=3):
        result = pipeline.process_detections(detections, t)
        if result.completed:
            logger.log(result.completed, columns)
    logger.close()
    assert logger.path is not None
    assert "_squat_" in logger.path.name
    with logger.path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0].keys()) == csv_fields(columns)
    assert rows[0]["exercise"] == "squat"
    assert [row["rep"] for row in rows] == ["1", "2", "3"]
    assert all(row["labels"] == "heel_lift" for row in rows)
    assert all(row["knee_valgus"] == "n/a" for row in rows)


def test_logger_creates_no_file_without_reps(tmp_path: Path) -> None:
    logger = CsvRepLogger(tmp_path)
    logger.new_session()
    logger.close()
    assert list(tmp_path.iterdir()) == []


def test_tracker_ignores_bystander_and_prefers_largest_at_start() -> None:
    athlete = detection(pose_at(SquatSpec(), 0.0))
    small = detection(pose_at(SquatSpec(), 0.0) * 0.5, offset_x=600.0)
    tracker = MainPersonTracker(keep_iou=0.3, max_lost_frames=5)
    chosen, is_new = tracker.update([small, athlete])
    assert chosen is athlete and is_new
    # A larger person appears elsewhere: keep following the athlete.
    big = detection(pose_at(SquatSpec(), 0.0) * 1.6, offset_x=-500.0)
    chosen, is_new = tracker.update([big, athlete])
    assert chosen is athlete and not is_new


def test_pipeline_result_without_person(cfg: FormGuardConfig) -> None:
    result = FormGuardPipeline(cfg, exercise="squat").process_detections([], 0.0)
    assert not result.person_found
    assert math.isnan(result.progress)
    assert result.completed is None
    assert np.isnan(result.inference_ms)
