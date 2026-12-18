"""FormGuard live demo: real-time squat / push-up form feedback from a webcam or a video file.

Examples::

    uv run python demo/live_demo.py                      # default webcam, squats, auto view
    uv run python demo/live_demo.py --exercise pushup    # push-ups (camera side-on, floor level)
    uv run python demo/live_demo.py --view side          # force side view
    uv run python demo/live_demo.py --source clip.mp4    # analyse a video file
    uv run python demo/live_demo.py --source clip.mp4 --no-display   # headless (logs + FPS only)
    uv run python demo/live_demo.py --list-cameras       # find an iPhone used as a webcam
    uv run python demo/live_demo.py --source 1 --no-mirror   # e.g. the iPhone (Continuity Camera)
    uv run python demo/live_demo.py --no-voice           # no voice coach

Keys: q / Esc quit, r reset session, e switch exercise (squat <-> push-up),
v cycle view (auto -> side -> front), m mute / unmute the voice coach, f fullscreen.
Each session's reps are logged to reports/sessions/<timestamp>_<exercise>_reps_log.csv
(numbers only, never video).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from formguard.coach import Coach
from formguard.config import (
    DEFAULT_CONFIG_PATH,
    EXERCISE_NAMES,
    REPO_ROOT,
    SPEECH_ENGINES,
    FormGuardConfig,
    load_config,
)
from formguard.overlay import Overlay
from formguard.pipeline import FormGuardPipeline
from formguard.pose import PoseEstimator
from formguard.session import CsvRepLogger, RepResult
from formguard.speech import Speaker, make_engine
from formguard.video import list_cameras, open_source

WINDOW = "FormGuard"
VIEW_CYCLE = ("auto", "side", "front")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", default="0", help="camera index (default 0) or video file path")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML config file")
    p.add_argument("--exercise", choices=EXERCISE_NAMES, help="override the config's exercise")
    p.add_argument("--view", choices=VIEW_CYCLE, help="override view mode from the config")
    p.add_argument("--model", help="override pose model weights (e.g. models/yolo11n-pose.pt)")
    p.add_argument("--device", help="override inference device (cpu, mps, cuda:0)")
    p.add_argument("--imgsz", type=int, help="override inference image size (multiple of 32)")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the webcam image")
    p.add_argument("--no-display", action="store_true", help="run without a window (video files)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    p.add_argument(
        "--voice",
        choices=(*SPEECH_ENGINES, "off"),
        help="voice coach engine (default: config); 'print' prints cues instead of speaking",
    )
    p.add_argument("--no-voice", action="store_true", help="no voice coach (same as --voice off)")
    p.add_argument("--list-cameras", action="store_true", help="list camera indices and exit")
    p.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "sessions",
        help="where the per-session reps CSV is written",
    )
    return p.parse_args()


def apply_overrides(cfg: FormGuardConfig, args: argparse.Namespace) -> FormGuardConfig:
    pose_changes = {
        key: value
        for key, value in (("model", args.model), ("device", args.device), ("imgsz", args.imgsz))
        if value is not None
    }
    if pose_changes:
        cfg = dataclasses.replace(cfg, pose=dataclasses.replace(cfg.pose, **pose_changes))
    if args.view:
        cfg = dataclasses.replace(cfg, view=dataclasses.replace(cfg.view, mode=args.view))
    if args.exercise:
        cfg = dataclasses.replace(cfg, exercise=args.exercise)
    voice = "off" if args.no_voice else args.voice
    if voice == "off":
        cfg = dataclasses.replace(cfg, coach=dataclasses.replace(cfg.coach, enabled=False))
    elif voice is not None:
        engine = dataclasses.replace(cfg.coach.voice, engine=voice)
        cfg = dataclasses.replace(cfg, coach=dataclasses.replace(cfg.coach, voice=engine))
    return cfg


def describe_rep(r: RepResult) -> str:
    labels = ", ".join(label.value for label in r.labels)
    view = r.rep.view.value if r.rep.view else "?"
    return (
        f"{r.exercise} rep {r.rep.index:>2} | {r.rep.duration_s:4.1f}s | view {view:<5} | "
        f"score {r.score:5.1f} | {labels}"
    )


class FpsMeter:
    """Smoothed instantaneous FPS plus totals for the end-of-run summary."""

    def __init__(self) -> None:
        self.fps = 0.0
        self.frames = 0
        self.inference_ms_total = 0.0
        self._start = time.perf_counter()
        self._last = self._start

    def tick(self, inference_ms: float) -> None:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.frames == 0 else 0.9 * self.fps + 0.1 * inst
        self.frames += 1
        self.inference_ms_total += inference_ms

    @property
    def average_fps(self) -> float:
        elapsed = time.perf_counter() - self._start
        return self.frames / elapsed if elapsed > 0 else 0.0

    @property
    def mean_inference_ms(self) -> float:
        return self.inference_ms_total / self.frames if self.frames else 0.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    if args.list_cameras:
        cameras = list_cameras()
        for index, width, height in cameras:
            print(f"camera {index}: {width}x{height}")
        if not cameras:
            print("No camera found (on macOS, check camera access in Privacy & Security).")
        print("Use one with --source <index>.")
        return
    cfg = apply_overrides(load_config(args.config), args)

    print(f"Loading pose model ({cfg.pose.model}, device={cfg.pose.device}) ...")
    estimator = PoseEstimator(cfg.pose)
    estimator.warmup(cfg.camera.height, cfg.camera.width)
    print(f"Using {estimator.model_path}")

    pipeline = FormGuardPipeline(cfg, estimator)
    overlay = Overlay(cfg)
    logger = CsvRepLogger(args.log_dir)
    source = open_source(args.source, cfg.camera)
    mirror = source.is_live and cfg.camera.mirror and not args.no_mirror
    display = not args.no_display
    meter = FpsMeter()
    fullscreen = False
    log_paths: list[Path] = []
    coach = Coach(cfg.coach, pipeline.exercise) if cfg.coach.enabled else None
    speaker = Speaker(make_engine(cfg.coach.voice), cfg.coach.voice.max_delay_s) if coach else None
    if speaker is not None:
        print(f"Voice coach: {speaker.engine.name} (press m to mute)")
    caption: str | None = None
    caption_until = 0.0

    if display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, cfg.camera.width, cfg.camera.height)

    try:
        while True:
            ok, frame, t = source.read()
            if not ok or frame is None:
                break
            if mirror:
                frame = np.asarray(cv2.flip(frame, 1), dtype=np.uint8)

            result = pipeline.process_frame(frame, t)
            meter.tick(result.inference_ms)
            if result.completed is not None:
                path = logger.log(result.completed, pipeline.exercise.csv_columns)
                if path not in log_paths:
                    log_paths.append(path)
                print(describe_rep(result.completed))
            if coach is not None and speaker is not None:
                for cue in coach.update(result, pipeline.session):
                    speaker.say(cue)
                    caption, caption_until = cue.text, result.t + cfg.ui.feedback_seconds

            if display:
                overlay.draw(
                    frame,
                    result,
                    pipeline.session,
                    fps=meter.fps,
                    view_mode=pipeline.view_mode,
                    exercise=pipeline.exercise,
                    caption=caption if result.t <= caption_until else None,
                    muted=speaker is not None and speaker.muted,
                )
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    pipeline.reset()
                    overlay.reset()
                    logger.new_session()
                    if coach is not None:
                        coach.reset()
                    print("-- session reset: hold the start position to recalibrate --")
                elif key == ord("e"):
                    names = EXERCISE_NAMES
                    name = names[(names.index(pipeline.exercise.name) + 1) % len(names)]
                    pipeline.set_exercise(name)
                    overlay.reset()
                    logger.new_session()
                    if coach is not None:
                        coach.set_exercise(pipeline.exercise)
                    print(f"-- exercise: {name} (new session) --")
                elif key == ord("v"):
                    mode = VIEW_CYCLE[(VIEW_CYCLE.index(pipeline.view_mode) + 1) % 3]
                    pipeline.set_view_mode(mode)
                    print(f"-- view mode: {mode} --")
                elif key == ord("m") and speaker is not None:
                    speaker.set_muted(not speaker.muted)
                    print(f"-- voice coach {'muted' if speaker.muted else 'on'} --")
                elif key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        WINDOW,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                    )
            if args.max_frames and meter.frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if speaker is not None:
            speaker.close()
        source.release()
        logger.close()
        if display:
            cv2.destroyAllWindows()

    score = pipeline.session.score
    print("\n=== FormGuard session summary ===")
    print(f"model           {Path(estimator.model_path).name} on {cfg.pose.device}")
    print(f"exercise        {pipeline.exercise.name}")
    print(f"frames          {meter.frames}")
    drawing = "incl. drawing" if display else "no display"
    print(f"average FPS     {meter.average_fps:.1f} (end-to-end, {drawing})")
    print(f"mean inference  {meter.mean_inference_ms:.1f} ms")
    print(f"reps (last session) {pipeline.session.rep_count}")
    print(f"session score   {score:.1f}" if score is not None else "session score   --")
    for path in log_paths:
        print(f"rep log         {path}")


if __name__ == "__main__":
    main()
