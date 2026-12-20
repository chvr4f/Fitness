from __future__ import annotations

import math

import pytest
from synth import SquatSpec, detection, pose_at, squat_session

from formguard.config import FormGuardConfig
from formguard.pipeline import FormGuardPipeline
from formguard.reps import Phase


def run(cfg: FormGuardConfig, stream, view_mode: str = "auto") -> FormGuardPipeline:
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    pipeline.set_view_mode(view_mode)
    for t, detections in stream:
        pipeline.process_detections(detections, t)
    return pipeline


def test_counts_clean_reps(cfg: FormGuardConfig) -> None:
    pipeline = run(cfg, squat_session(SquatSpec(), reps=5))
    assert pipeline.counter.count == 5
    assert pipeline.counter.phase is Phase.TOP


def test_counts_reps_with_keypoint_noise(cfg: FormGuardConfig) -> None:
    for seed in range(3):
        stream = squat_session(SquatSpec(view="front"), reps=6, noise_px=2.0, seed=seed)
        assert run(cfg, stream).counter.count == 6


def test_counts_back_to_back_reps_without_rest(cfg: FormGuardConfig) -> None:
    spec = SquatSpec(rest_s=0.0, down_s=0.8, up_s=0.8)
    assert run(cfg, squat_session(spec, reps=4)).counter.count == 4


def test_half_bends_are_not_reps(cfg: FormGuardConfig) -> None:
    spec = SquatSpec(thigh_deg=45.0, shin_deg=15.0)  # hip_rel only drops to ~0.73
    assert run(cfg, squat_session(spec, reps=4)).counter.count == 0


def test_shallow_squats_are_counted(cfg: FormGuardConfig) -> None:
    spec = SquatSpec(thigh_deg=65.0)  # hip_rel ~0.5: a real (quarter) squat, but shallow
    assert run(cfg, squat_session(spec, reps=3)).counter.count == 3


def test_too_fast_bounce_is_rejected(cfg: FormGuardConfig) -> None:
    spec = SquatSpec(down_s=0.2, up_s=0.2)  # 0.4 s total, below min_duration_s
    assert run(cfg, squat_session(spec, reps=3)).counter.count == 0


def test_no_reps_before_calibration(cfg: FormGuardConfig) -> None:
    stream = squat_session(SquatSpec(), reps=2, lead_s=0.0)
    pipeline = run(cfg, stream[:15])
    assert not pipeline.counter.calibrated


@pytest.mark.parametrize("gap_start", [10, 30], ids=["before-descent", "mid-descent"])
def test_long_tracking_loss_drops_the_rep(cfg: FormGuardConfig, gap_start: int) -> None:
    """If the athlete is lost for long and reappears mid-squat, that squat must not count."""
    stream = squat_session(SquatSpec(down_s=1.5, up_s=1.5), reps=1)
    lead = int(1.5 * 30)
    gap = range(lead + gap_start, lead + gap_start + cfg.squat.reps.max_missing_frames + 5)
    stream = [(t, [] if i in gap else d) for i, (t, d) in enumerate(stream)]
    assert run(cfg, stream).counter.count == 0


def test_short_tracking_loss_keeps_the_rep(cfg: FormGuardConfig) -> None:
    stream = squat_session(SquatSpec(down_s=1.5, up_s=1.5), reps=1)
    gap = range(45 + 30, 45 + 30 + 5)  # 5 missing frames mid-rep
    stream = [(t, [] if i in gap else d) for i, (t, d) in enumerate(stream)]
    assert run(cfg, stream).counter.count == 1


def test_calibration_is_complete_only_after_holding_still(cfg: FormGuardConfig) -> None:
    """An athlete who keeps moving fills the calibration window, which must not look finished."""
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    for i in range(90):
        depth = 0.5 + 0.5 * math.sin(i / 5)
        moving = [detection(pose_at(SquatSpec(), depth))]
        assert pipeline.process_detections(moving, i / 30).calibration < 1.0
    still = [detection(pose_at(SquatSpec(), 0.0))]
    results = [pipeline.process_detections(still, 3.0 + i / 30) for i in range(45)]
    assert pipeline.counter.calibrated and results[-1].calibration == 1.0


def test_interrupt_drops_the_rep_but_keeps_the_calibration(cfg: FormGuardConfig) -> None:
    stream = squat_session(SquatSpec(), reps=2)
    middle = next(
        i for i, (t, _) in enumerate(stream) if t > 1.5 + 2.8 + 0.8
    )  # lead-in, first rep with its rest, then on the way down
    pipeline = run(cfg, stream[:middle])
    assert pipeline.counter.in_rep and pipeline.counter.count == 1
    pipeline.interrupt()
    assert pipeline.counter.calibrated and not pipeline.counter.in_rep
    for t, detections in stream[middle:]:
        pipeline.process_detections(detections, t)
    assert pipeline.session.rep_count == 1  # the interrupted rep is not counted


def test_interrupt_while_calibrating_starts_calibration_again(cfg: FormGuardConfig) -> None:
    pipeline = run(cfg, squat_session(SquatSpec(), reps=0, lead_s=0.2))
    assert 0 < pipeline.counter.calibration_fraction < 1
    pipeline.interrupt()
    assert pipeline.counter.calibration_fraction == 0
    assert pipeline.counter.phase is Phase.CALIBRATING
