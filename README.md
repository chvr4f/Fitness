# FormGuard

Real-time **squat and push-up form feedback** from a laptop webcam. FormGuard tracks the
athlete's pose, counts reps, checks each rep for common form errors, and gives a 0–100 form score
per rep and per session. A **voice coach** counts reps out loud, guides you into position and
calls out the most important correction. It will become a biomechanics risk signal in the SportGuard AI platform.
Push-ups are the exercise of the class demo: their limits are learned from hand-labelled reps.
The limits for squats are set by hand.

It comes as a [web app](#run-the-web-app) that coaches you through a set, and as a plain
[OpenCV window](#run-the-live-demo).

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
| Depth | `insufficient_depth` | the shoulders must come down to about a quarter of the body length above the hands (≤ 0.267) |
| Hip sag | `hip_sag` | body bent more than 9.2° at the hips, hips below the straight shoulder–ankle line |
| Hip pike | `hip_pike` | body bent more than 13.4° at the hips, hips above that line |
| Lockout | `incomplete_lockout` | arms straight (≥ 145°) at the top before each rep |

The first three limits are learned from hand-labelled push-ups ([Form classifier](#form-classifier-phase-4)).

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
| 4 | Form classifier (GRU / 1D-CNN) vs rule baseline, rules learned from hand labels | **done** (in review) |
| 5a | Web app (FastAPI + React): choose an exercise, get coached, see a summary | **done** (in review) |
| 5b | Accounts and workout history (MySQL), integration in SportGuard AI | |
| 6 | ONNX/OpenVINO export, Gradio fallback, backup recording mode | |

## Setup

Requires macOS/Linux/Windows with a webcam. Python 3.11 is managed by [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install uv once (skip if `uv --version` works)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install Python 3.11 + all dependencies into .venv
uv sync
```

The demo uses our fine-tuned pose model, `models/formguard-pose-mixed.pt`. Model files are not in
git: copy it into `models/`, or make it yourself ([Pose fine-tuning](#pose-fine-tuning-phase-3)).
Without it the demo warns and uses the pretrained `yolo26n-pose.pt` (~7 MB, downloaded on the first
run), which follows push-ups less well.
If YOLO26 is unavailable, FormGuard falls back to `yolo11n-pose.pt` automatically.

## Run the web app

```bash
uv run python scripts/run_app.py               # then everything happens in the browser
uv run python scripts/run_app.py --port 8001   # if port 8000 is already in use
```

The first start builds the page, which needs [Node.js](https://nodejs.org) 22.12 or newer (and the
internet, once). After that it also works offline. Stop it with `Ctrl+C`.

1. **Choose** push-ups or squats, and a rep goal if you want one.
2. **Get ready.** Allow the camera. The coach helps until three boxes are ticked: whole body in the
   picture, right angle to the camera, holding the start position. Then: "Ready. Go!"
3. **Train.** The whole bottom of the screen turns green for a good rep and orange for one to fix,
   so you can see it from the floor. The gauge on the right fills downwards; the line is low enough.
4. **Summary:** every rep with its score, and the most common mistake next to the right way. It opens
   by itself 2.5 s after the goal is reached, or after 8 s without a rep (25 s while a goal is still
   open), so nobody has to walk to the computer.

| Key | Action |
|---|---|
| `Space` | pause / continue (the time in between does not count) |
| `S` | finish the set and show the summary |
| `M` | mute / unmute the coach |
| `F` | full screen |

**Camera:** choose it on the "Get ready" screen, for example an iPhone (see
[Using an iPhone](#using-an-iphone-as-the-camera-easier-push-up-demo)). The camera tips below for
[squats](#camera-setup-squats) and [push-ups](#camera-setup-push-ups) apply here too.

**Privacy:** the browser sends small pictures to the Python program on the same computer. They are
analysed in memory and dropped: nothing is saved, not even the scores yet. The server answers only
to this computer (`127.0.0.1`) and refuses connections from other websites.

**How it works:** the page (`web/`, React + TypeScript) sends JPEG pictures (640 px, the size the pose
model looks at) over a WebSocket. The server (`src/formguard/api/`, FastAPI) runs the same pipeline
and coach as the live demo and answers with the skeleton, the rep count and what to say; the browser
speaks it. Page texts, goals and timings are in [`configs/web_app.yaml`](configs/web_app.yaml).

## Run the live demo

The same analysis in a plain OpenCV window, without a browser. Good as a backup; it also takes video
files and writes a rep log.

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
| Holding the start pose still | "Ready. Go!" |
| Each rep | "3." plus the costliest fault of that rep ("3. Go lower"), "Better!" after a fixed fault, "Great form!" every 3 good reps in a row |
| A fault lasting during a rep | "Hips up", "Chest up", "Push your knees out", … |
| 8 s without a rep | "Set done. 10 reps, average score 86." |
| With a rep goal (web app) | "10. Goal reached!", or "4 reps to go" after 8 s of rest |

It does not nag: the same cue is not repeated within 8 s, there is at most one live cue per rep,
and a late rep count or correction is skipped rather than said late. A new rep count, and
"Ready. Go!", cut off anything still being said. All phrases and timings are in the `coach:` section of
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

- Each exercise has one **rep signal** that falls on the way down:
  `hip_rel = (knee_y - hip_y) / (ankle_y - knee_y)` for squats (~1 standing, 0 at
  thigh-parallel) and `shoulder_height = (wrist_y - shoulder_y) / body length` for push-ups
  (~0.4 with straight arms, ~0.2 at the bottom). **Progress** `= 1 - signal / rest_signal`
  normalises it to the athlete's own start position (calibrated at the start, slowly updated
  between reps), so one state machine counts both exercises.
- Reps: `CALIBRATING → TOP → DESCENDING → BOTTOM → ASCENDING → TOP`, with hysteresis,
  a minimum depth and plausible duration, so half movements and jitter are not counted.
- A push-up also counts when the athlete does not come all the way back up: it ends once they have
  risen half of the way and then rest or go down again. If they hold still at a new height (the
  camera was moved, say), that becomes the new top.
- Push-up depth is judged from how low the shoulders get, not from the elbow angle: an elbow that
  points at the camera looks straight. The limits for depth, sagging and too high hips are learned
  from hand-labelled push-ups, see [Form classifier](#form-classifier-phase-4).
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
- Push-up feedback is not perfect: on people it had never seen, the rules criticised 14 % of the
  correct reps and missed some faults (see [Form classifier](#form-classifier-phase-4)). The limit
  for "arms not straight at the top" is still set by hand. Do a dry run with your own camera
  before a live demo; all limits are in the config.
- Counting starts only after the athlete has held the top position still for about half a second.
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
| Mendeley 10.17632/kgbb3yn47p.3 "Multi-View Raw Video Dataset of Seven Fitness Exercises" (CC BY 4.0) | form classifier: push-ups with our own labels (see [Push-up labels](#push-up-labels-phase-4)); squats `correct` vs `incorrect` (good/bad per video) | [data.mendeley.com/datasets/kgbb3yn47p/3](https://data.mendeley.com/datasets/kgbb3yn47p/3): download **one** of the three zips (3.1 GB each, same videos) in a browser | `mendeley_fitness_videos/` (extracted) |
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

## Push-up labels (Phase 4)

The Mendeley videos are only labelled "good" or "bad" per video, and those labels turned out to be
unreliable: 9 pairs of push-up and squat files are identical copies, 5 of them labelled both good
and bad, and "bad" does not say what is wrong. So every side-view push-up (the angle of the live
demo) is labelled again by hand, rep by rep and by mistake.

```bash
uv run python scripts/label_reps.py --person a                  # opens the page in the browser
uv run python scripts/label_reps.py --person b --second-person  # a second person: the first 80 reps
uv run python scripts/label_reps.py --report                    # label counts, agreement (kappa)
```

The page plays one rep at a time. `1` (correct) and `0` (can't tell) save at once; `2` too shallow,
`3` hips sagging, `4` hips too high and `5` arms not straight at the top can be combined and are
saved with `Enter`. `S` is slow motion, `Space` pauses, `,` and `.` step through the pictures, `←`
goes back to correct an answer. Every answer is saved immediately: stop with Ctrl+C and run the
same command again to continue.

- **Unbiased:** reps are shown in random order, without the dataset's label, the file name or the
  detected skeleton. Two people should label independently, without discussing single reps.
- **Reps:** 471 from 45 videos of 24 people, cut from the height of the shoulders above the hands
  (`src/formguard/data/pushup_segment.py`), including very shallow reps.
- **Copies:** videos filed under the wrong person are listed in `configs/datasets.yaml`
  (`mendeley.misfiled`) and skipped, so nobody ends up in both the training and the test set.
- **Files:** `annotations/pushup_side/reps.csv` (rep number -> video and frames) and one
  `labels_<name>.csv` per person. They hold no video. Use a letter or initials as the name, because
  the repository is public. Do not change the rep cutting settings once labels exist: labels refer
  to the rep numbers.
- The page runs on `127.0.0.1` only; the videos never leave the computer.

## Form classifier (Phase 4)

Can a network trained on labelled push-ups judge form better than hand-written rules?

```bash
uv run python scripts/eval_form.py    # 2-3 minutes; writes reports/form_eval/
```

453 clearly labelled push-ups of 24 people (18 more were "can't tell"). **Leave-one-person-out:**
each person is judged by models and limits learned from the other 23 only.

![Mean F1 of every method](reports/form_eval/form_eval.png)

| Method | Mean F1 (95 % interval) | Correct reps criticised | Whole verdict right |
|---|---|---|---|
| previous rules (elbow angle, limits set by hand) | 0.33 (0.15 to 0.42) | 55 % | 45 % |
| previous rules, limits learned | 0.51 (0.33 to 0.60) | 19 % | 73 % |
| **new rules: shoulder height, limits learned (in the demo)** | **0.55 (0.38 to 0.65)** | **14 %** | **77 %** |
| logistic regression on 7 measurements | 0.51 (0.32 to 0.64) | 15 % | 73 % |
| 1D-CNN on the joint paths | 0.41 (0.24 to 0.50) | 29 % | 63 % |
| GRU on the joint paths | 0.44 (0.30 to 0.51) | 23 % | 65 % |

- **The labels helped, the networks did not.** Learning the rules' limits from the labels and
  measuring depth by shoulder height gains +0.22 mean F1 (95 % interval +0.12 to +0.33) over the
  previous rules. Both networks score below the new rules (clearly for the CNN, within the margin
  of error for the GRU). They fit their training people almost perfectly (AUC 0.97-0.98) but carry
  over less well to new people: 23 people are too few to learn from raw joint paths.
- So the demo uses the new rules, which can also explain their verdict.
- The live counter now finds 459 of the 471 labelled reps, before 386. It used to skip very
  shallow push-ups and those of people who do not come all the way back up.

Limits of this result:

- One person labelled the reps. Agreement with a second person is not measured yet
  (`label_reps.py --person b --second-person`).
- Faults are rare: too shallow 48 reps of 8 people, hips sagging 36 of 6, hips too high 41 of 11.
  Hence the wide intervals. "Arms not straight" occurs for one person, so it cannot be tested.
- The depth measure was chosen among four on the same people, and the counter settings were tuned
  on the same videos, whose rep list was itself cut by shoulder height. Expect somewhat lower
  numbers on new recordings.
- Side view, 15 fps phone videos from a few gyms. Not a medical assessment.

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

cd web
npm test                   # the page's own logic: what to say when, figures
npm run dev                # page with live reload, next to: run_app.py --no-browser
```

The tests use synthetic stick-figure squats and push-ups (`tests/synth.py`) with a known rep
count and known faults (depth, lean, valgus, heel lift; elbow depth, hip sag/pike, lockout),
and run the whole pipeline after the pose model, including an overlay smoke test and the
voice coach's cues (speech itself is tested with a fake engine, so the tests are silent).
The web server is tested the same way, with synthetic poses instead of a camera.
Dataset converters are tested on small fake copies of each dataset's real file layout
(`tests/datafakes.py`).

## Project layout

```
configs/formguard.yaml     all live-pipeline thresholds
configs/web_app.yaml       web app: page texts, rep goals, picture quality, port
configs/datasets.yaml      dataset paths, label maps, split settings
configs/gym_pose.yaml      Ultralytics dataset config for pose fine-tuning
configs/gym_pose_labels_only.yaml  the same set without pseudo-labels (ablation)
configs/pose_finetune.yaml fine-tuning settings (full / frozen / labels_only variants, mixing)
configs/form_classifier.yaml  form classifier: faults, training, evaluation
configs/coco_pose_val.yaml COCO val2017 keypoints (general-pose regression check)
src/formguard/
  config.py                typed, strict YAML config loading
  keypoints.py             COCO-17 indices, skeleton, flip indices
  pose.py                  YOLO pose loading (with fallback), inference, main-person tracking
  features.py              EMA smoothing, view detection, angles, squat features (hip_rel, ...)
  pushup.py                push-up features (shoulder height, elbow angle, hip line) + checks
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
  labelling.py             manual push-up labels: rep list, label files, agreement
  form_features.py         what the form classifiers see: joint paths and measurements of a rep
  form_model.py            1D-CNN, GRU and logistic regression for push-up faults
  form_eval.py             rules vs classifiers, leave-one-person-out
  label_server.py          local web server of the labelling page (label_page.html)
  pose_eval.py             PCK, detection rate, feature errors, confidence intervals over videos
  api/                     web app server
    app.py                 FastAPI: page settings, live WebSocket, serves the built page
    session.py             one set: pictures in, skeleton + reps + cues + summary out
    messages.py            the messages between page and server
    config.py              loads configs/web_app.yaml
  data/
    samples.py             common rep-sample format, resampling to 64 frames
    keypoint_maps.py       MediaPipe-33 / Penn-13 -> COCO-17
    segment.py             offline rep cutting (same state machine as live)
    pushup_segment.py      offline push-up cutting that keeps very shallow reps (for labelling)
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
  label_reps.py            label push-up reps by hand in the browser
  eval_form.py             push-up rules vs trained classifiers: report in reports/form_eval/
  train_pose.py            fine-tune the pose model (one variant)
  watch_training.py        live progress of the fine-tuning runs
  eval_pose.py             pretrained vs fine-tuned: tables + chart in reports/pose_eval/
  run_app.py               start the web app
web/                       the web page (React + TypeScript + Vite)
  src/screens/             Choose, Live (get ready + training), Summary
  src/live.ts              sends camera pictures, receives the analysis
  src/speech.ts            the coach's voice in the browser
  src/pose.ts, Figure.tsx  the moving figures that show a mistake and the right way
demo/live_demo.py          OpenCV live demo
annotations/pushup_side/   manual push-up labels (text only, committed)
tests/                     pytest suite, synthetic squat/push-up generator, fake datasets
models/                    downloaded weights (gitignored)
data/                      raw datasets and derived data (gitignored)
reports/sessions/          rep CSV logs (gitignored)
reports/pose_eval/         pose evaluation results (committed)
reports/form_eval/         form classifier results (committed)
runs/                      Ultralytics training runs (gitignored)
```

Later phases add workout history (MySQL) and `demo/gradio_app.py`.
