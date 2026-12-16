# FormGuard

Real-time **back-squat form feedback** from a laptop webcam. FormGuard tracks the athlete's pose,
counts reps, checks each rep for common form errors, and gives a 0–100 form score per rep and per
session. It will become a biomechanics risk signal in the SportGuard AI platform.

> **Form feedback / injury-risk indicator only — not a medical diagnosis.**
> FormGuard never stores video: only keypoint-derived numbers, labels and scores.

| Check | Label | View | What is measured |
|---|---|---|---|
| Depth | `insufficient_depth` | side + front | lowest `hip_rel` must reach about thigh-parallel |
| Forward lean | `excessive_forward_lean` | side | trunk angle vs vertical **and** vs shin angle, in the deep part of the rep |
| Knee valgus | `knee_valgus` | front | knee width / ankle width ratio in the deep part of the rep |
| Heel lift | `heel_lift` | side | ankle rise during the rep, as a fraction of shin length |

A check that cannot be judged from the current view is reported as `n/a`, never as a pass.
Lean, valgus and heel lift must last at least 0.2 s to count, so one-frame keypoint glitches
never flag a rep.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Live webcam demo: pretrained pose model + rule-based checks, rep counting, score, CSV log | **done** |
| 2 | Data tooling: frame extraction, label conversion, rep sequences | next |
| 3 | Pose fine-tuning + before/after evaluation | |
| 4 | Form classifier (GRU / 1D-CNN) vs rule baseline | |
| 5 | FastAPI + MySQL + React integration | |
| 6 | ONNX/OpenVINO export, Gradio fallback, backup recording mode | |

## Setup

Requires macOS/Linux/Windows with a webcam. Python 3.11 is managed by [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install uv once (skip if `uv --version` works)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install Python 3.11 + all dependencies into .venv
uv sync
```

The pose model weights (`yolo26n-pose.pt`, ~7 MB) are downloaded into `models/` on the first run.
If YOLO26 is unavailable, FormGuard falls back to `yolo11n-pose.pt` automatically.

## Run the live demo

```bash
uv run python demo/live_demo.py                  # webcam 0, view detected automatically
uv run python demo/live_demo.py --view side      # force side view
uv run python demo/live_demo.py --view front     # force front view
uv run python demo/live_demo.py --source 1       # another camera
uv run python demo/live_demo.py --source clip.mp4                # analyse a video file
uv run python demo/live_demo.py --source clip.mp4 --no-display   # headless: CSV + FPS summary
uv run python demo/live_demo.py --device mps --imgsz 480         # faster on Apple silicon
```

| Key | Action |
|---|---|
| `q` / `Esc` | quit (prints a session summary) |
| `r` | reset: new session, new CSV, recalibrate standing pose |
| `v` | cycle view mode: auto → side → front |
| `f` | toggle fullscreen |

On macOS the first run asks for camera permission for your terminal (or VS Code). If the camera
does not open, allow it in *System Settings → Privacy & Security → Camera* and restart the terminal.

### How to stand

1. Put the laptop on a table, camera roughly at hip height, **2.5–3 m away**. Your whole body,
   feet included, must be visible during the full squat.
2. **Side view** (depth, forward lean, heel lift): stand side-on to the camera.
   **Front view** (depth, knee valgus): face the camera.
3. Stand still for about a second until the calibration message disappears, then squat.
   Each rep is evaluated when you return to standing.

### What you see

- Skeleton: the torso turns red on excessive lean, thighs green once depth is reached and red on
  knee valgus, shins red on heel lift.
- Left panel: rep count, session score, phase, view, FPS and inference time.
- Right gauge: live depth with a white line at the depth target.
- Bottom: feedback for the last rep and a timeline of rep scores.

### Rep log

Every session writes `reports/sessions/<timestamp>_reps_log.csv`, one row per rep: timing, view,
the measured metric of each check, pass/fail/n/a per check, labels, feedback and score.

## How it works

```
frame -> YOLO pose (17 COCO keypoints) -> main person (largest, then tracked by IoU)
      -> EMA smoothing -> side/front view detection -> per-frame features
      -> rep state machine on hip_rel -> rule checks -> rep score -> session score -> CSV
```

- `hip_rel = (knee_y - hip_y) / (ankle_y - knee_y)` is ~1 standing, 0 at thigh-parallel and
  negative below. Depth **progress** `= 1 - hip_rel / standing_hip_rel` normalises it to the
  athlete's own standing pose (calibrated at the start, slowly updated between reps).
- Reps: `CALIBRATING → STANDING → DESCENDING → BOTTOM → ASCENDING → STANDING`, with hysteresis,
  a minimum depth and plausible duration, so half bends and jitter are not counted.
- View: shoulder width / torso length (~0.7 facing the camera, ~0 side-on), median-filtered,
  never switched in the middle of a rep.
- Faults: lean, valgus and heel lift must persist for `min_duration_s` (0.2 s); the body side
  used for side-view measurements is locked for the whole rep to avoid jumps.
- Score: each failed check costs 50–100% of its weight depending on how far past the threshold
  it went. Session score = mean rep score.

### Measured speed (Apple M4, YOLO26n-pose, 720p input)

| Device | imgsz | Inference | Pipeline + overlay |
|---|---|---|---|
| CPU | 640 | 21 ms | ~45 FPS |
| CPU | 480 | 15 ms | ~60 FPS |
| MPS (GPU) | 640 | 11 ms | ~80 FPS |

The live demo is additionally capped by the webcam frame rate (usually 30 FPS).

### Known limitations

- Diagonal (45°) camera angles are ambiguous for auto view detection: force the view with
  `--view` or the `v` key, or stand clearly side-on / facing the camera.
- Heel lift is inferred from the ankle keypoint (COCO has no heel/toe points), so the feet must
  be fully in frame and the camera must not move.

**All thresholds are in [`configs/formguard.yaml`](configs/formguard.yaml)**, with comments. The
loader rejects missing keys, unknown keys (typos) and inconsistent values.

## Development

```bash
uv run pytest              # unit + pipeline tests on synthetic squats (no camera needed)
uv run ruff check .        # lint
uv run ruff format .       # format
uv run mypy src demo       # type check
```

The tests use a synthetic stick-figure squat generator (`tests/synth.py`) with a known rep
count, depth, lean, valgus and heel lift, and run the whole pipeline after the pose model.

## Project layout

```
configs/formguard.yaml     all thresholds
src/formguard/
  config.py                typed, strict YAML config loading
  keypoints.py             COCO-17 indices, skeleton, flip indices
  pose.py                  YOLO pose loading (with fallback), inference, main-person tracking
  features.py              EMA smoothing, view detection, angles, hip_rel, valgus ratio, velocities
  reps.py                  calibration + rep segmentation state machine
  rules.py                 rule-based checks (baseline for the learned classifier)
  scoring.py               rep and session scores
  session.py               session state + CSV rep log
  pipeline.py              the per-frame pipeline used by every front end
  overlay.py               OpenCV drawing
  video.py                 threaded webcam reader, video file reader
demo/live_demo.py          OpenCV live demo
tests/                     pytest suite + synthetic squat generator
models/                    downloaded weights (gitignored)
reports/sessions/          rep CSV logs (gitignored)
```

Later phases add `scripts/` (data + training + evaluation), `data/` (gitignored datasets),
`api/`, `web/` and `demo/gradio_app.py`.
