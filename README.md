# FormGuard

Real-time **squat and push-up form feedback** from a laptop webcam. FormGuard tracks the
athlete's pose, counts reps, checks each rep for common form errors, and gives a 0–100 form score
per rep and per session. A **voice coach** counts reps out loud, guides you into position and
calls out the most important correction. It will become a biomechanics risk signal in the SportGuard AI platform.
The back squat is the main exercise (it has the labelled datasets used for fine-tuning and the
classifier); push-ups are rule-based and suit a classroom demo where squats are not possible.

> **Form feedback / injury-risk indicator only — not a medical diagnosis.**
> FormGuard never stores video: only keypoint-derived numbers, labels and scores.

**Squat checks**

| Check | Label | View | What is measured |
|---|---|---|---|
| Depth | `insufficient_depth` | side + front | lowest `hip_rel` must reach about thigh-parallel |
| Forward lean | `excessive_forward_lean` | side | trunk angle vs vertical **and** vs shin angle, in the deep part of the rep |
| Knee valgus | `knee_valgus` | front | knee width / ankle width ratio in the deep part of the rep |
| Heel lift | `heel_lift` | side | ankle rise during the rep, as a fraction of shin length |

**Push-up checks** (side view only)

| Check | Label | What is measured |
|---|---|---|
| Depth | `insufficient_depth` | elbows must bend to about 90° (≤ 100°) |
| Hip sag | `hip_sag` | hips more than 15° below the straight shoulder–ankle line |
| Hip pike | `hip_pike` | hips more than 20° above that line |
| Lockout | `incomplete_lockout` | arms straight (≥ 145°) at the top before each rep |

A check that cannot be judged from the current view is reported as `n/a`, never as a pass.
Faults must last at least 0.2 s to count, so one-frame keypoint glitches never flag a rep.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Live webcam demo: pretrained pose model + rule-based checks, rep counting, score, CSV log | **done** |
| 2 | Data tooling: frame extraction, label conversion, rep sequences | **done** |
| 2b | Push-ups as a second exercise for the class demo (rules only) | **done** |
| 2c | Voice coach: spoken rep counts, setup guidance and corrections | **done** |
| 3 | Pose fine-tuning + before/after evaluation | **done** (in review) |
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
uv run python demo/live_demo.py                  # webcam 0, squats, view detected automatically
uv run python demo/live_demo.py --exercise pushup  # push-ups
uv run python demo/live_demo.py --view side      # force side view
uv run python demo/live_demo.py --view front     # force front view
uv run python demo/live_demo.py --source 1       # another camera (e.g. an iPhone, see below)
uv run python demo/live_demo.py --list-cameras   # which camera numbers exist
uv run python demo/live_demo.py --no-voice       # no voice coach
uv run python demo/live_demo.py --source clip.mp4                # analyse a video file
uv run python demo/live_demo.py --source clip.mp4 --no-display   # headless: CSV + FPS summary
uv run python demo/live_demo.py --device mps --imgsz 480         # faster on Apple silicon
```

| Key | Action |
|---|---|
| `q` / `Esc` | quit (prints a session summary) |
| `r` | reset: new session, new CSV, recalibrate the start position |
| `e` | switch exercise: squat ↔ push-up (starts a new session) |
| `v` | cycle view mode: auto → side → front |
| `m` | mute / unmute the voice coach (its cues stay on screen as subtitles) |
| `f` | toggle fullscreen |

On macOS the first run asks for camera permission for your terminal (or VS Code). If the camera
does not open, allow it in *System Settings → Privacy & Security → Camera* and restart the terminal.

The default exercise is `exercise:` in `configs/formguard.yaml` (`squat`); `--exercise` or the
`e` key overrides it.

### Camera setup: squats

1. Put the laptop on a table, camera roughly at hip height, **2.5–3 m away**. Your whole body,
   feet included, must be visible during the full squat.
2. **Side view** (depth, forward lean, heel lift): stand side-on to the camera.
   **Front view** (depth, knee valgus): face the camera.
3. Stand still for about a second until the calibration message disappears, then squat.
   Each rep is evaluated when you return to standing.

### Camera setup: push-ups

1. Put the laptop **on the floor** (or a low chair), about **2 m to your side**, so the camera
   sees you exactly side-on. Head to feet must stay in frame, including at the bottom.
2. Keep the view on `auto` and check that the panel says `View: side`. If it says `front`,
   turn the laptop until you are side-on: do **not** force side view with a diagonal camera.
   Tested on real diagonal footage, forced side view counts fake reps and false sag/pike,
   because elbow angles and the hip line are distorted at an angle.
3. Hold the top of a push-up (arms straight) until the calibration message disappears, then
   go. Each rep is evaluated when you are back at the top. Standing up or kneeling pauses
   counting (the trunk must be at least 50° from vertical).

### Using an iPhone as the camera (easier push-up demo)

On a Mac, an iPhone can be the webcam (**Continuity Camera**, iPhone XR or newer with iOS 16+,
macOS 13+, same Apple ID, Wi-Fi and Bluetooth on; a USB cable is more reliable). FormGuard keeps
running on the Mac; the phone only films, so it can sit on the floor exactly side-on.

1. Put the iPhone in landscape on a stand, locked and not moving.
2. `uv run python demo/live_demo.py --list-cameras`: the iPhone is usually the number that is
   not the built-in camera (often `1`).
3. `uv run python demo/live_demo.py --exercise pushup --source 1 --no-mirror`

### Voice coach

The coach speaks with the computer's built-in voice: no internet, no extra install, and only
the speaker is used (no microphone, nothing recorded). Speech runs in the background, so the
video never slows down. What it says:

| When | Example |
|---|---|
| Start / exercise switch | "Push-ups. Side-on to the camera, then hold the top of a push-up." |
| Setup problem lasting 2 s | "Step into the camera view", "Step back, I need to see your whole body", "Turn sideways to the camera" (push-ups), "Get into the top of a push-up and hold still" |
| Start pose calibrated | "Ready. Go!" |
| Each rep | "3." plus the costliest fault of that rep ("3. Go lower"), "Better!" after a fixed fault, "Great form!" every 3 good reps in a row |
| A fault lasting during a rep | "Hips up", "Chest up", "Push your knees out", … |
| 8 s without a rep | "Set done. 10 reps, average score 86." |

It does not nag: the same cue is not repeated within 8 s, there is at most one live cue per rep,
and a late rep count or correction is skipped rather than said late. A new rep count cuts off
anything still being said. All phrases and timings are in the `coach:` section of
[`configs/formguard.yaml`](configs/formguard.yaml).

Voices: macOS `say` (default voice `Samantha`; list them with `say -v '?'`), Windows SAPI
through PowerShell, Linux `espeak-ng`. Only the macOS voice was tested; on other systems
check it before a demo. `--voice print` prints the cues instead of speaking.

### What you see

- Skeleton: segments turn red while a fault is happening: torso (squat lean / push-up hips),
  thighs (valgus), shins (heel lift). The thighs (squat) or arms (push-up) turn green once
  depth is reached.
- Left panel: exercise, rep count, session score, phase, view, FPS and inference time.
- Right gauge: live depth, with a white line at the squat depth target.
- Bottom: feedback for the last rep and a timeline of rep scores.
- Above it: the voice coach's latest cue as a subtitle (also when muted).

### Rep log

Every session writes `reports/sessions/<timestamp>_<exercise>_reps_log.csv`, one row per rep:
timing, view, the measured metric of each check, pass/fail/n/a per check, labels, feedback and
score. Switching exercise starts a new file (the columns differ).

## How it works

```
frame -> YOLO pose (17 COCO keypoints) -> main person (largest, then tracked by IoU)
      -> EMA smoothing -> side/front view detection -> per-frame features (per exercise)
      -> rep state machine on the rep signal -> rule checks -> rep score -> session score -> CSV
```

- Each exercise has one **rep signal**, high at the top and ~0 at the bottom, built from the
  same height ratio on the leg or the arm:
  `hip_rel = (knee_y - hip_y) / (ankle_y - knee_y)` for squats (~1 standing, 0 at
  thigh-parallel) and `shoulder_rel = (elbow_y - shoulder_y) / (wrist_y - elbow_y)` for
  push-ups (~1.2 arms straight, ~0 at the bottom: the forearm plays the shin, the upper arm the
  thigh). **Progress** `= 1 - signal / rest_signal` normalises it to the athlete's own start
  position (calibrated at the start, slowly updated between reps), so one state machine with
  one set of thresholds counts both exercises.
- Reps: `CALIBRATING → TOP → DESCENDING → BOTTOM → ASCENDING → TOP`, with hysteresis,
  a minimum depth and plausible duration, so half movements and jitter are not counted.
- Push-up depth is judged from the elbow angle rather than `shoulder_rel`: on real video the
  forearms tilt, so shoulder height is only a loose proxy for "elbows at 90°".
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

- Diagonal (45°) camera angles are ambiguous for auto view detection. For squats, force the
  view with `--view` or the `v` key, or stand clearly side-on / facing the camera. For
  push-ups, turn the camera instead (see above).
- Push-up thresholds were tuned on the synthetic tests and checked on only one real side-view
  rep: a public-domain US Navy technique video (Wikimedia Commons), where a correct rep
  measured elbows 57° at the bottom, 158° at the top and a hip line within ±11°. Do a dry run
  with your own camera before a live demo; all limits are in the config.
- Heel lift is inferred from the ankle keypoint (COCO has no heel/toe points), so the feet must
  be fully in frame and the camera must not move.

**All thresholds are in [`configs/formguard.yaml`](configs/formguard.yaml)**, with comments. The
loader rejects missing keys, unknown keys (typos) and inconsistent values.

## Datasets

Only public datasets are used. Download each one yourself into `data/raw/<folder>/` (the whole
`data/` folder is gitignored), then run the checks and converters below.

| Dataset | Used for | Download | Put it in `data/raw/…` |
|---|---|---|---|
| Zenodo 18859797 "Non-standard Squat Posture Detection" (CC BY 4.0) | form classifier: `correct`, `insufficient_depth`, `excessive_forward_lean` | [zenodo.org/records/18859797](https://zenodo.org/records/18859797): `02_Err_GoodMorning.zip` alone contains all three classes | `zenodo_squat_skeleton/` (zips can stay zipped) |
| Mendeley 10.17632/kgbb3yn47p.3 "Multi-View Raw Video Dataset of Seven Fitness Exercises" (CC BY 4.0) | form classifier: `correct` vs `incorrect` (good/bad per video) | [data.mendeley.com/datasets/kgbb3yn47p/3](https://data.mendeley.com/datasets/kgbb3yn47p/3): download **one** of the three zips (3.1 GB each, same videos) in a browser | `mendeley_fitness_videos/` (extracted) |
| Zenodo 17558630 "Squat Dataset" (Binus, CC BY 4.0) | single-frame classifier: `correct`, `excessive_forward_lean` (Bad Back), `heel_lift` (Bad Heel) | [zenodo.org/records/17558630](https://zenodo.org/records/17558630): `Dataset.zip` (824 MB) | `binus_squat/` (extracted) |
| Penn Action | pose fine-tuning + gym test set (squat and push-up videos) | [Penn Action project page](http://dreamdragon.github.io/PennAction/): `Penn_Action.tar.gz` (3.2 GB) | `penn_action/` (extracted: `Penn_Action/frames`, `Penn_Action/labels`) |
| COCO 2017 val keypoints | checks that fine-tuning did not break general pose detection | see [Pose fine-tuning](#pose-fine-tuning-phase-3) | `coco_pose/coco-pose/` |
| Roboflow Universe `godviewai/workout_pose-46fqd` | pose fine-tuning + gym test frames | [universe.roboflow.com/godviewai/workout_pose-46fqd](https://universe.roboflow.com/godviewai/workout_pose-46fqd): free account, export as **"YOLOv8 Pose"** | `roboflow_workout_pose/` (extracted: `data.yaml`, `train/`, `valid/`, `test/`) |

```bash
uv run python scripts/check_raw_data.py        # fast: what was found, labels, parsing problems
uv run python scripts/prepare_sequences.py     # rep samples + subject-wise splits -> data/sequences/
uv run python scripts/prepare_pose_data.py     # YOLO-pose fine-tuning set -> data/pose/gym_pose/
uv run python scripts/extract_frames.py data/raw/mendeley_fitness_videos --keyword squat --out data/frames
```

`prepare_sequences.py` runs the pose model over the Mendeley videos once (add `--device mps`
on Apple silicon) and caches the keypoints in `data/keypoints/`; reruns are fast. Use
`--dataset <name>` to convert one dataset and `--limit N` for a quick trial.

### Common sample format

Every rep from every dataset becomes the same thing (`src/formguard/data/samples.py`):
COCO-17 keypoints `(64, 17, 2)` resampled to 64 frames, in image-height units (so angles are
undistorted), with visibility, label, view, subject id, source file and rep index. Single-image
datasets (Binus) use 1 frame. One `.npz` per dataset in `data/sequences/`, plus `splits.csv`
and `report.txt`.

### Splits

`splits.csv` gives every sample a train/val/test split **and** a cross-validation fold. All
samples of one person are always in the same split and fold, so test scores measure
generalisation to new people. Rare labels are spread over test and val first; a label recorded
from a single person stays in train (and `report.txt` warns that it cannot be tested on unseen
people). Binus has no subject ids, so its own train/test split is kept.

### What the data looks like (checked on the real Zenodo files)

| Label | Clips | Subjects | Median lowest `hip_rel` | Median max trunk lean |
|---|---|---|---|---|
| correct (standard) | 193 | 17 | -0.24 | 28° |
| insufficient_depth (shallow) | 23 | 4 | 0.10 | 29° |
| excessive_forward_lean (good-morning) | 10 | **1** (p01) | 0.46 | 50° |

- The record says 22 subjects, but the files contain 17; all good-morning clips are from p01.
- Each clip is exactly one rep. Camera angles vary (mostly diagonal), per the paper.
- Coordinates are normalised by width and height, and the video size is not published.
  `zenodo_skeleton.aspect_ratio` (default 16:9) only affects angles, not `hip_rel`.
- "Shallow" reps bottom out right at the depth rule's threshold, so the rule baseline will
  miss many of them. Phase 4 measures this.

## Pose fine-tuning (Phase 3)

The pretrained YOLO26n-pose model is fine-tuned on squat and push-up frames, then compared with
the pretrained model on **held-out videos** (Penn Action's own test videos: no video, and so no
near-identical frame, is in two splits).

```bash
# 1. Data: Penn Action (see "Datasets") -> YOLO pose format, manifest.csv, pseudo-labels
uv run python scripts/prepare_pose_data.py
#    ablation set without pseudo-labels (for the labels_only variant)
uv run python scripts/prepare_pose_data.py --no-pseudo-labels --out data/pose/gym_pose_labels_only

# 2. COCO val2017 keypoints (general-pose check, ~860 MB)
mkdir -p data/raw/coco_pose && cd data/raw/coco_pose
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip
curl -LO http://images.cocodataset.org/zips/val2017.zip
unzip -q coco2017labels-pose.zip 'coco-pose/labels/val2017/*' 'coco-pose/val2017.txt'
unzip -q val2017.zip -d coco-pose/images
cd ../../..

# 3. Fine-tune (the GPU is picked automatically: NVIDIA, else Apple, else CPU)
uv run python scripts/train_pose.py --variant full         # all layers
uv run python scripts/train_pose.py --variant frozen       # backbone frozen, neck + head trained
uv run python scripts/train_pose.py --variant labels_only  # ablation: full, no pseudo-labels
uv run python scripts/watch_training.py                    # live progress, from another terminal

# 4. Mix the fine-tuned and the pretrained weights (share chosen on the val videos)
uv run python scripts/mix_pose.py

# 5. Evaluate every model in models/ on the gym test set, COCO val and two real videos
#    (default --device mps; use --device 0 on an NVIDIA PC)
uv run python scripts/eval_pose.py --coco configs/coco_pose_val.yaml \
    --video path/to/squat_side.mp4:squat --video path/to/pushups_side.mp4:pushup
```

### Training on a Windows PC with an NVIDIA GPU

Fine-tuning takes about 4 min per epoch on a fanless MacBook Air (and makes it hot). A PC with an
NVIDIA GPU is faster: a laptop RTX 3050 with 4 GB took about 2.4 min per epoch, 70 min per
variant. On Windows, `uv sync` installs PyTorch's CUDA build by itself (see `[tool.uv.sources]`
in `pyproject.toml`). In PowerShell:

```powershell
# 0. Update the NVIDIA driver (NVIDIA App): PyTorch's CUDA 13.2 build needs a recent one.
# 1. Install uv and git, then get the code
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/chvr4f/Fitness.git
cd Fitness
git switch phase3
uv sync

# 2. The prepared data + base model, zipped on the Mac (see below), into the project folder
Expand-Archive path\to\formguard_pose_data.zip -DestinationPath .

# 3. Check the GPU is used: should print True and the GPU's name
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Train the three variants
#    "CUDA out of memory": add --batch 8 (4 GB GPU) or --batch 16 (8 GB)
#    "The paging file is too small": add --workers 0
uv run python scripts/train_pose.py --variant all

# 5. Zip the results for the Mac
tar -a -c -f formguard_results.zip models/formguard-pose-full.pt models/formguard-pose-frozen.pt models/formguard-pose-labels_only.pt reports/pose_eval runs/pose
```

The data zip is made on the Mac, after `prepare_pose_data.py`, with
`zip -r -X -n .jpg formguard_pose_data.zip data/pose/gym_pose data/pose/gym_pose_labels_only models/yolo26n-pose.pt -x "*.cache"`.
Back on the Mac, `unzip -o formguard_results.zip` in the project folder, then run the evaluation.

**Pseudo-labels.** Penn Action labels 13 body joints of one person per frame: no face points,
no position for many hidden joints, and no bystanders or spotters. Ultralytics trains a
keypoint's confidence towards "labelled or not" and every unlabelled person towards
"background", so training on those labels as they are teaches the model that faces have no
keypoints and that bystanders are not people. Before training, `prepare_pose_data.py` therefore
runs the pretrained model on the **train and val** images, fills unlabelled keypoints (face
points and hidden joints) where its confidence is ≥ 0.5, and adds confident people
that overlap no labelled person (`pseudo_labels` in `configs/datasets.yaml`). Existing labels
never change, and the **test split is never pseudo-labelled**: every score below is against the
real Penn labels. The `labels_only` variant measures what the pseudo-labels change.

**Penn joint order.** Penn Action's README gives no joint order, and the usual reading (left
before right) is wrong for this data: on Penn's test videos the pretrained COCO model agrees
with the labels at a median PCK@0.1 of 0.21 (squat) and 0.50 (push-up) read that way, and 0.90
and 0.80 with right before left. Front, side **and back** views all agree,
so it is the index order, not a viewer-centred left/right. `PENN13_TO_COCO17` uses right-first;
training on the swapped labels would have taught the model to confuse the two sides.

**Penn placeholder joints.** For most joints marked invisible, Penn stores a filler position
next to the image's top-left corner, such as (0.75, 0.75), instead of no position: 20% of the
joints in the training videos and 24% in the test videos. Read as real positions they are wrong
training targets and impossible test targets (no model can score above about 0.75). The
converter leaves them unlabelled; the other hidden joints have real positions and are kept.

Training settings are in [`configs/pose_finetune.yaml`](configs/pose_finetune.yaml). Each run
saves its best checkpoint as `models/formguard-pose-<variant>.pt` and its training curve as
`reports/pose_eval/train_<variant>.csv`. Add `--epochs 1 --fraction 0.05` for a quick trial.

**Weight mixing.** Fine-tuning on gym videos only makes the model worse on general photos.
`mix_pose.py` averages the fine-tuned (`full`) and the pretrained weights, which needs no
training, and saves `models/formguard-pose-mixed.pt`. It tries several shares on the
**validation** videos and keeps the smallest fine-tuned share that loses at most 0.01 PCK@0.1
(`mix` in the config). The test videos and COCO play no part in that choice.

`eval_pose.py` writes `reports/pose_eval/pose_eval.md` (tables), `results.json` and
`pck_per_keypoint.png`:

- **OKS mAP50-95 / mAP50**: the standard COCO keypoint metric (Ultralytics validator).
- **PCK@α**: share of labelled keypoints within α × the person's box size of the label.
  People the model misses count as misses. **Usable PCK** also requires the keypoint
  confidence to pass `pose.kpt_conf`, because FormGuard ignores keypoints below it.
- **Feature error**: mean absolute error of the angles and ratios FormGuard's checks use
  (elbow, knee and hip angle, trunk lean, `hip_rel`, `shoulder_rel`), from predicted vs
  labelled keypoints. This is what decides whether a check fires.
- Every metric is also given per exercise (`penn_action/squat`, `penn_action/pushup`).
- **Videos**: rep count and check results of the full pipeline on each `--video`.
- **Confidence intervals** resample whole videos, because the frames of one video are near-copies.

### Results

Test set: 5,577 frames from 223 Penn Action videos that were not used for training. Full tables:
[`reports/pose_eval/pose_eval.md`](reports/pose_eval/pose_eval.md).

| Model | PCK@0.1 all | Push-up | Squat | Usable PCK@0.1 | Elbow angle error | COCO OKS mAP50-95 |
|---|---|---|---|---|---|---|
| pretrained | 0.742 | 0.600 | 0.817 | 0.731 | 22.4° | **0.568** |
| full | **0.907** | 0.879 | 0.922 | 0.897 | 13.5° | 0.236 |
| frozen | **0.907** | 0.872 | **0.926** | 0.897 | 13.2° | 0.321 |
| labels_only | 0.906 | **0.884** | 0.918 | 0.838 | **13.1°** | 0.021 |
| mixed (0.7 full + 0.3 pretrained) | **0.907** | 0.881 | 0.921 | **0.898** | 13.4° | 0.378 |

![PCK@0.1 per keypoint](reports/pose_eval/pck_per_keypoint.png)

- **Fine-tuning helps:** +0.165 PCK@0.1 (95% interval +0.14 to +0.19), and +0.28 on push-ups.
  Every joint improves, elbows the most (0.60-0.63 to 0.90-0.91).
- **The fine-tuned models are tied on gym videos.** They differ in what they forget.
- **Forgetting is real:** on COCO's general photos `full` falls from 0.568 to 0.236. Freezing the
  backbone helps a little (0.321), mixing the weights helps more (0.378) and costs nothing on gym
  videos. `mixed` is still clearly below the pretrained model on general photos.
- **Pseudo-labels are needed:** `labels_only` has the same gym PCK but collapses on COCO (0.021)
  and counts 0 of the 2 squats in the real squat clip. Its gym OKS mAP is the highest (0.732)
  only because it no longer detects the unlabelled bystanders, so that metric misleads here.
- **Speed is unchanged** (same architecture): about 46 FPS on an Apple M4 CPU without display.

Limits: one training run per variant, so small differences between fine-tuned models mean
nothing; train and test videos come from the same dataset, so the gain on other cameras may
differ; and on the two real clips the pretrained and mixed models give identical verdicts, so a
better rep count or better form feedback is **not shown** yet.

## Development

```bash
uv run pytest              # unit + pipeline tests on synthetic squats/push-ups (no camera)
uv run ruff check .        # lint
uv run ruff format .       # format
uv run mypy src demo scripts   # type check
```

The tests use synthetic stick-figure squats and push-ups (`tests/synth.py`) with a known rep
count and known faults (depth, lean, valgus, heel lift; elbow depth, hip sag/pike, lockout),
and run the whole pipeline after the pose model, including an overlay smoke test and the
voice coach's cues (speech itself is tested with a fake engine, so the tests are silent).
Dataset converters are tested on small fake copies of each dataset's real file layout
(`tests/datafakes.py`).

## Project layout

```
configs/formguard.yaml     all live-pipeline thresholds
configs/datasets.yaml      dataset paths, label maps, split settings
configs/gym_pose.yaml      Ultralytics dataset config for pose fine-tuning
configs/gym_pose_labels_only.yaml  the same set without pseudo-labels (ablation)
configs/pose_finetune.yaml fine-tuning settings (full / frozen / labels_only variants, mixing)
configs/coco_pose_val.yaml COCO val2017 keypoints (general-pose regression check)
src/formguard/
  config.py                typed, strict YAML config loading
  keypoints.py             COCO-17 indices, skeleton, flip indices
  pose.py                  YOLO pose loading (with fallback), inference, main-person tracking
  features.py              EMA smoothing, view detection, angles, squat features (hip_rel, ...)
  pushup.py                push-up features (shoulder_rel, elbow angle, hip line) + checks
  exercises.py             squat / push-up definitions used by the pipeline and the overlay
  reps.py                  calibration + rep segmentation state machine (any exercise)
  rules.py                 shared check types + squat checks (baseline for the classifier)
  scoring.py               rep and session scores
  session.py               session state + CSV rep log
  pipeline.py              the per-frame pipeline used by every front end
  overlay.py               OpenCV drawing
  coach.py                 voice coach: what to say, and when
  speech.py                text-to-speech on a background thread (macOS / Windows / Linux)
  video.py                 threaded webcam reader, video file reader
  pose_finetune.py         fine-tuning config -> Ultralytics training arguments, weight mixing
  pose_eval.py             PCK, detection rate, feature errors, confidence intervals over videos
  data/
    samples.py             common rep-sample format, resampling to 64 frames
    keypoint_maps.py       MediaPipe-33 / Penn-13 -> COCO-17
    segment.py             offline rep cutting (same state machine as live)
    video_keypoints.py     pose over a whole video, cached
    splits.py              subject-wise splits + CV folds
    yolo_pose.py           YOLO-pose label read/write
    frames.py              frame sampling from videos
    pseudo_labels.py       fill gaps in the pose labels with the pretrained model
    sources/               one converter per dataset
scripts/
  check_raw_data.py        what is in data/raw, parsing problems
  prepare_sequences.py     form datasets -> data/sequences/*.npz + splits.csv
  prepare_pose_data.py     Roboflow + Penn Action -> data/pose/gym_pose (YOLO pose)
  extract_frames.py        sample frames from videos for labelling
  train_pose.py            fine-tune the pose model (one variant)
  watch_training.py        live progress of the fine-tuning runs
  eval_pose.py             pretrained vs fine-tuned: tables + chart in reports/pose_eval/
demo/live_demo.py          OpenCV live demo
tests/                     pytest suite, synthetic squat/push-up generator, fake datasets
models/                    downloaded weights (gitignored)
data/                      raw datasets and derived data (gitignored)
reports/sessions/          rep CSV logs (gitignored)
reports/pose_eval/         pose evaluation results (committed)
runs/                      Ultralytics training runs (gitignored)
```

Later phases add the classifier scripts, `api/`, `web/` and `demo/gradio_app.py`.
