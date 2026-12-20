# Push-up form: rules against trained classifiers

453 hand-labelled side-view push-ups of 24 people: 328 correct, too shallow 48 (8 people), hips sagging 36 (6 people), hips too high 41 (11 people). A rep can have several faults.

Every person is judged by a model or limit that was learned from the other people only.
**Mean F1** is the main score: it rewards finding the faults and punishes false alarms,
and every fault counts the same. Intervals: 95 %, resampling whole people.

| Method | Mean F1 | Compared with the new rules | Correct reps criticised | Whole verdict right |
|---|---|---|---|---|
| always correct | 0.00 (0.00 to 0.00) | -0.55 (-0.65 to -0.38) | 0% | 73% |
| previous rules | 0.33 (0.15 to 0.42) | -0.22 (-0.33 to -0.12) | 55% | 45% |
| previous rules, retuned | 0.51 (0.33 to 0.60) | -0.04 (-0.10 to +0.03) | 19% | 73% |
| new rules | 0.55 (0.38 to 0.65) |  | 14% | 77% |
| logistic regression | 0.51 (0.32 to 0.64) | -0.04 (-0.13 to +0.06) | 15% | 73% |
| 1D-CNN | 0.41 (0.24 to 0.50) | -0.15 (-0.28 to -0.01) | 29% | 63% |
| GRU | 0.44 (0.30 to 0.51) | -0.11 (-0.24 to +0.01) | 23% | 65% |

## Per fault

Found = share of the faulty reps that are reported. Right = share of the reports that are true.

| Method | Too shallow: found / right | Hips sagging: found / right | Hips too high: found / right |
|---|---|---|---|
| previous rules | 98% / 18% | 8% / 43% | 41% / 81% |
| previous rules, retuned | 52% / 42% | 67% / 44% | 49% / 59% |
| new rules | 88% / 45% | 67% / 44% | 49% / 59% |
| logistic regression | 58% / 64% | 58% / 36% | 51% / 43% |
| 1D-CNN | 42% / 22% | 39% / 30% | 66% / 54% |
| GRU | 46% / 34% | 47% / 24% | 61% / 61% |
