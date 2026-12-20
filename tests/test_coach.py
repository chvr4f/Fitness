from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from synth import (
    PushupSpec,
    SquatSpec,
    default_conf,
    detection,
    pose_at,
    pushup_at,
    pushup_session,
    squat_session,
)

from formguard.coach import Coach, Cue, CueKind, exercise_phrases
from formguard.config import ConfigError, FormGuardConfig
from formguard.exercises import make_exercise
from formguard.keypoints import KP
from formguard.pipeline import FormGuardPipeline
from formguard.pose import Detection

FPS = 30.0
Stream = list[tuple[float, list[Detection]]]


def run_coach(
    cfg: FormGuardConfig, stream: Stream, exercise: str = "pushup", goal: int | None = None
) -> list[Cue]:
    pipeline = FormGuardPipeline(cfg, exercise=exercise)
    coach = Coach(cfg.coach, pipeline.exercise, goal)
    cues: list[Cue] = []
    for t, detections in stream:
        cues += coach.update(pipeline.process_detections(detections, t), pipeline.session)
    return cues


def then(stream: Stream, more: Stream) -> Stream:
    """``more`` played right after ``stream``."""
    start = stream[-1][0] + 1.0 / FPS if stream else 0.0
    return [*stream, *((start + t, d) for t, d in more)]


def hold(detections: list[Detection], seconds: float) -> Stream:
    return [(i / FPS, detections) for i in range(int(seconds * FPS))]


def texts(cues: list[Cue], kind: CueKind) -> list[str]:
    return [c.text for c in cues if c.kind is kind]


def phrase(cfg: FormGuardConfig, exercise: str, key: str) -> str:
    return cfg.coach.phrases.exercises[exercise][key]


def test_good_set_counts_praises_and_summarises(cfg: FormGuardConfig) -> None:
    stream = pushup_session(PushupSpec(), reps=3)
    top = [detection(pushup_at(PushupSpec(), 0.0), default_conf("side"))]
    cues = run_coach(cfg, then(stream, hold(top, cfg.coach.set_end_s + 1.0)))

    assert cues[0].kind is CueKind.START and cues[0].t == 0.0
    assert texts(cues, CueKind.READY) == [cfg.coach.phrases.ready]
    assert texts(cues, CueKind.REP) == ["1.", "2.", f"3. {cfg.coach.phrases.great_form}"]
    assert texts(cues, CueKind.SUMMARY) == ["Set done. 3 reps, average score 100."]
    assert not texts(cues, CueKind.SETUP) and not texts(cues, CueKind.LIVE)
    kinds = [c.kind for c in cues]
    assert kinds.index(CueKind.READY) < kinds.index(CueKind.REP)


def test_fault_is_corrected_once_then_praised_when_fixed(cfg: FormGuardConfig) -> None:
    shallow = PushupSpec(bottom_elbow_deg=125.0)
    stream = then(pushup_session(shallow, reps=2), pushup_session(PushupSpec(), reps=1, lead_s=0))
    cues = run_coach(cfg, stream)

    go_lower = phrase(cfg, "pushup", "insufficient_depth")
    reps = texts(cues, CueKind.REP)
    assert reps == [f"1. {go_lower}", "2.", f"3. {cfg.coach.phrases.better}"]  # no repeat < 8 s


def test_lasting_fault_gets_a_live_cue_and_is_not_repeated_after_the_rep(
    cfg: FormGuardConfig,
) -> None:
    sag = PushupSpec(hip_bend_deg=30.0, down_s=1.5, up_s=1.5)
    cues = run_coach(cfg, pushup_session(sag, reps=1))

    hips_up = phrase(cfg, "pushup", "hip_sag")
    assert texts(cues, CueKind.LIVE) == [hips_up]
    assert texts(cues, CueKind.REP) == ["1."]  # already said during the rep


def test_not_ready_while_still_moving(cfg: FormGuardConfig) -> None:
    moving = [
        (i / FPS, [detection(pushup_at(PushupSpec(), 0.5 + 0.5 * np.sin(i / 5)))])
        for i in range(120)
    ]
    cues = run_coach(cfg, moving)
    assert not texts(cues, CueKind.READY)
    assert texts(cues, CueKind.SETUP) == [phrase(cfg, "pushup", "get_in_position")]


def test_rep_goal(cfg: FormGuardConfig) -> None:
    phrases, top = cfg.coach.phrases, [detection(pushup_at(PushupSpec(), 0.0))]
    set_of_two = pushup_session(PushupSpec(), reps=2)
    cues = run_coach(cfg, then(set_of_two, hold(top, cfg.coach.set_end_s + 1.0)), goal=2)
    assert texts(cues, CueKind.REP) == ["1.", f"2. {phrases.goal_reached}"]
    assert texts(cues, CueKind.SUMMARY) == ["Set done. 2 reps, average score 100."]

    # Resting before the goal: one reminder, and the set ends only after a longer rest.
    cues = run_coach(cfg, then(set_of_two, hold(top, cfg.coach.goal_set_end_s + 1.0)), goal=5)
    assert texts(cues, CueKind.TO_GO) == ["3 reps to go"]
    assert texts(cues, CueKind.SUMMARY) == ["Set done. 2 reps, average score 100."]
    to_go, summary = (
        next(c for c in cues if c.kind is k) for k in (CueKind.TO_GO, CueKind.SUMMARY)
    )
    assert summary.t - to_go.t == pytest.approx(
        cfg.coach.goal_set_end_s - cfg.coach.set_end_s, abs=0.1
    )


def test_setup_guidance(cfg: FormGuardConfig) -> None:
    phrases = cfg.coach.phrases
    # nobody in view: said after setup_delay_s, then not again within repeat_s
    cues = run_coach(cfg, hold([], 5.0))
    setup = [c for c in cues if c.kind is CueKind.SETUP]
    assert [c.text for c in setup] == [phrases.no_person]
    assert setup[0].t == pytest.approx(cfg.coach.setup_delay_s, abs=0.05)

    # feet out of frame
    conf = default_conf("side")
    conf[[KP.L_ANKLE, KP.R_ANKLE]] = 0.0
    cropped = [detection(pose_at(SquatSpec(), 0.0), conf)]
    assert texts(run_coach(cfg, hold(cropped, 3.0), "squat"), CueKind.SETUP) == [phrases.step_back]

    # push-ups filmed from the front
    facing = squat_session(SquatSpec(view="front"), reps=0, lead_s=3.0)
    assert texts(run_coach(cfg, facing), CueKind.SETUP) == [phrases.turn_side]

    # standing side-on in push-up mode: not in the start position
    standing = squat_session(SquatSpec(), reps=0, lead_s=3.0)
    assert texts(run_coach(cfg, standing), CueKind.SETUP) == [
        phrase(cfg, "pushup", "get_in_position")
    ]


def test_no_setup_nagging_during_a_good_set(cfg: FormGuardConfig) -> None:
    cues = run_coach(cfg, squat_session(SquatSpec(), reps=2), exercise="squat")
    assert not texts(cues, CueKind.SETUP)
    assert texts(cues, CueKind.REP) == ["1.", "2."]


def test_reset_and_exercise_switch_announce_again(cfg: FormGuardConfig) -> None:
    pipeline = FormGuardPipeline(cfg, exercise="squat")
    coach = Coach(cfg.coach, pipeline.exercise)
    frame = pipeline.process_detections([], 0.0)
    assert texts(coach.update(frame, pipeline.session), CueKind.START) == [
        phrase(cfg, "squat", "start")
    ]
    assert not texts(coach.update(frame, pipeline.session), CueKind.START)
    pipeline.set_exercise("pushup")
    coach.set_exercise(pipeline.exercise)
    assert texts(coach.update(frame, pipeline.session), CueKind.START) == [
        phrase(cfg, "pushup", "start")
    ]


def test_every_exercise_has_complete_phrases(cfg: FormGuardConfig) -> None:
    for name in ("squat", "pushup"):
        exercise_phrases(cfg.coach.phrases, make_exercise(name, cfg))

    squat = dict(cfg.coach.phrases.exercises["squat"])
    del squat["heel_lift"]
    phrases = dataclasses.replace(
        cfg.coach.phrases, exercises={**cfg.coach.phrases.exercises, "squat": squat}
    )
    with pytest.raises(ConfigError, match="heel_lift"):
        exercise_phrases(phrases, make_exercise("squat", cfg))
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg.coach.phrases, set_done="Done. {count}")


def test_rep_count_wins_over_everything(cfg: FormGuardConfig) -> None:
    cues = [Cue(kind, "x", 0.0) for kind in CueKind]
    top = max(cues, key=lambda c: c.priority)
    assert top.kind is CueKind.REP and top.interrupts
    assert {c.kind for c in cues if c.interrupts} == {CueKind.REP, CueKind.READY}
    assert np.isfinite(top.t)
