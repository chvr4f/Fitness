# Pose fine-tuning: evaluation

Split `test` of `configs/gym_pose.yaml`; image size 640.
Inference is the median time per image on `mps`, after a warm-up (the live demo's CPU frame rate is measured separately).

## Gym test set (held-out videos)

Only the athlete is labelled in this set, so OKS mAP counts every correctly found bystander as a false detection. PCK does not, and is the main metric here.

| Model | OKS mAP50-95 | OKS mAP50 | Detected | PCK@0.05 | PCK@0.1 | PCK@0.2 | Usable PCK@0.1 | Inference |
|---|---|---|---|---|---|---|---|---|
| pretrained | 0.377 | 0.692 | 0.848 | 0.548 | 0.742 | 0.834 | 0.731 | 15.3 ms |
| full | 0.607 | 0.814 | 0.944 | 0.775 | 0.907 | 0.945 | 0.897 | 13.3 ms |
| frozen | 0.577 | 0.790 | 0.945 | 0.770 | 0.907 | 0.945 | 0.897 | 15.9 ms |
| labels_only | 0.732 | 0.965 | 0.941 | 0.786 | 0.906 | 0.940 | 0.838 | 16.2 ms |
| mixed | 0.603 | 0.814 | 0.945 | 0.769 | 0.907 | 0.946 | 0.898 | 15.7 ms |

PCK@0.1 per group:

| Model | penn_action/pushup | penn_action/squat |
|---|---|---|
| pretrained | 0.600 | 0.817 |
| full | 0.879 | 0.922 |
| frozen | 0.872 | 0.926 |
| labels_only | 0.884 | 0.918 |
| mixed | 0.881 | 0.921 |

PCK@0.1 compared with `pretrained` (95% confidence interval, resampling whole videos):

| Model | all (223 videos) | penn_action/pushup (107 videos) | penn_action/squat (116 videos) |
|---|---|---|---|
| full | +0.165 (+0.143 to +0.190) | +0.279 (+0.234 to +0.326) | +0.105 (+0.087 to +0.125) |
| frozen | +0.165 (+0.143 to +0.188) | +0.271 (+0.230 to +0.317) | +0.109 (+0.090 to +0.128) |
| labels_only | +0.164 (+0.140 to +0.190) | +0.284 (+0.239 to +0.331) | +0.101 (+0.079 to +0.123) |
| mixed | +0.165 (+0.142 to +0.190) | +0.280 (+0.237 to +0.326) | +0.104 (+0.086 to +0.123) |

Mean absolute error of the rule features (lower is better):

| Model | elbow_angle (deg) | knee_angle (deg) | hip_angle (deg) | trunk_lean (deg) | shoulder_rel (ratio) | hip_rel (ratio) |
|---|---|---|---|---|---|---|
| pretrained | 22.42 | 16.58 | 17.21 | 7.41 | 0.57 | 0.21 |
| full | 13.47 | 10.95 | 10.89 | 6.56 | 0.25 | 0.20 |
| frozen | 13.19 | 10.74 | 10.73 | 6.97 | 0.25 | 0.18 |
| labels_only | 13.09 | 10.33 | 10.84 | 6.38 | 0.24 | 0.19 |
| mixed | 13.40 | 10.64 | 11.03 | 6.56 | 0.25 | 0.20 |

## COCO val2017 (general)

| Model | OKS mAP50-95 | OKS mAP50 | Detected | PCK@0.05 | PCK@0.1 | PCK@0.2 | Usable PCK@0.1 | Inference |
|---|---|---|---|---|---|---|---|---|
| pretrained | 0.568 | 0.826 | 0.738 | 0.616 | 0.716 | 0.758 | 0.689 | 15.0 ms |
| full | 0.236 | 0.467 | 0.421 | 0.315 | 0.402 | 0.454 | 0.379 | 17.7 ms |
| frozen | 0.321 | 0.611 | 0.538 | 0.405 | 0.519 | 0.579 | 0.491 | 18.6 ms |
| labels_only | 0.021 | 0.091 | 0.112 | 0.054 | 0.095 | 0.120 | 0.054 | 17.5 ms |
| mixed | 0.378 | 0.652 | 0.565 | 0.448 | 0.551 | 0.604 | 0.525 | 18.3 ms |

Mean absolute error of the rule features (lower is better):

| Model | elbow_angle (deg) | trunk_lean (deg) | shoulder_rel (ratio) | hip_angle (deg) | knee_angle (deg) | hip_rel (ratio) |
|---|---|---|---|---|---|---|
| pretrained | 15.72 | 4.18 | 0.70 | 9.74 | 10.79 | 0.24 |
| full | 30.36 | 5.44 | 1.37 | 13.14 | 15.59 | 0.29 |
| frozen | 27.66 | 5.38 | 1.10 | 12.63 | 14.63 | 0.26 |
| labels_only | 72.15 | 7.16 | 4.26 | 14.16 | 14.71 | 0.28 |
| mixed | 22.75 | 4.82 | 1.27 | 11.74 | 13.96 | 0.27 |

## Live pipeline on video clips

| Model | Video | Reps | Labels | Scores |
|---|---|---|---|---|
| pretrained | navy_pushups.mp4 (pushup) | 1 | correct | 100.0 |
| pretrained | squat_demo.webm (squat) | 2 | correct, correct | 100.0, 100.0 |
| full | navy_pushups.mp4 (pushup) | 1 | correct | 100.0 |
| full | squat_demo.webm (squat) | 2 | correct, correct | 100.0, 100.0 |
| frozen | navy_pushups.mp4 (pushup) | 1 | correct | 100.0 |
| frozen | squat_demo.webm (squat) | 2 | correct, correct | 100.0, 100.0 |
| labels_only | navy_pushups.mp4 (pushup) | 2 | incomplete_lockout, correct | 80.0, 100.0 |
| labels_only | squat_demo.webm (squat) | 0 | - | - |
| mixed | navy_pushups.mp4 (pushup) | 1 | correct | 100.0 |
| mixed | squat_demo.webm (squat) | 2 | correct, correct | 100.0, 100.0 |
