"""Subject-wise splitting and offline rep segmentation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from datafakes import squat_keypoints
from synth import SquatSpec, default_conf

from formguard.config import FormGuardConfig
from formguard.data.config import load_datasets_config
from formguard.data.samples import Sample
from formguard.data.segment import detect_view, estimate_standing, segment_reps, sequence_features
from formguard.data.splits import assign_splits, split_report
from formguard.features import View


def _sample(subject: str, label: str, split: str = "") -> Sample:
    return Sample(
        keypoints=np.zeros((1, 17, 2), np.float32),
        visibility=np.ones((1, 17), np.float32),
        label=label,
        dataset="toy",
        subject_id=subject,
        view="side",
        source="x",
        rep_index=1,
        fps=30.0,
        source_frames=1,
        split=split,
    )


def _zenodo_like() -> list[Sample]:
    """Mirrors the real Zenodo imbalance: one rare label in 1 subject, one in 4 of 17."""
    samples = [_sample(f"z:p{i:02d}", "correct") for i in range(1, 18) for _ in range(8)]
    samples += [_sample("z:p01", "excessive_forward_lean") for _ in range(10)]
    samples += [_sample(f"z:p0{i}", "insufficient_depth") for i in (1, 2, 3, 4) for _ in range(5)]
    return samples


def test_subjects_never_cross_splits_or_folds() -> None:
    rows = assign_splits(_zenodo_like(), load_datasets_config().splits)
    split_of, fold_of = defaultdict(set), defaultdict(set)
    for r in rows:
        split_of[r.subject_id].add(r.split)
        fold_of[r.subject_id].add(r.fold)
    assert all(len(s) == 1 for s in split_of.values())
    assert all(len(f) == 1 for f in fold_of.values())


def test_rare_labels_are_spread_and_single_subject_label_stays_in_train() -> None:
    rows = assign_splits(_zenodo_like(), load_datasets_config().splits)
    by_label = defaultdict(set)
    for r in rows:
        by_label[r.label].add(r.split)
    assert by_label["excessive_forward_lean"] == {"train"}  # only subject p01 has it
    assert {"train", "val", "test"} <= by_label["insufficient_depth"]
    report = split_report(rows)
    assert "single subject (z:p01)" in report


def test_split_sizes_follow_fractions_and_are_deterministic() -> None:
    cfg = load_datasets_config().splits
    rows = assign_splits(_zenodo_like(), cfg)
    test_share = sum(r.split == "test" for r in rows) / len(rows)
    assert 0.1 <= test_share <= 0.3
    assert rows == assign_splits(_zenodo_like(), cfg)


def test_predefined_split_is_kept() -> None:
    samples = [_sample("", "correct", "train") for _ in range(20)]
    samples += [_sample("", "heel_lift", "test") for _ in range(5)]
    rows = assign_splits(samples, load_datasets_config().splits)
    assert {r.split for r in rows if r.label == "heel_lift"} == {"test"}
    assert sum(r.split == "val" for r in rows) == 3  # 15% of the 20 train samples
    assert "no subject ids" in split_report(rows)


def _features(spec: SquatSpec, reps: int, cfg: FormGuardConfig):
    kp = squat_keypoints(spec, reps=reps)
    conf = np.tile(default_conf(spec.view), (len(kp), 1))
    return sequence_features(
        kp, conf, np.arange(len(kp)) / 30.0, View(spec.view), cfg.pose.kpt_conf
    )


def test_offline_segmentation_finds_every_rep(cfg: FormGuardConfig) -> None:
    spans = segment_reps(_features(SquatSpec(), 3, cfg), cfg.squat.reps, cfg.squat.calibration)
    assert len(spans) == 3
    assert all(a.end < b.start for a, b in zip(spans, spans[1:], strict=False))
    # 2 s reps at 30 fps; a span runs between near-upright frames (progress < stand_return),
    # so the slow first/last part of the movement and the standing pauses are excluded.
    assert all(30 <= s.length <= 60 for s in spans)


def test_offline_segmentation_without_standing(cfg: FormGuardConfig) -> None:
    features = _features(SquatSpec(), 1, cfg)
    deep = [f for f in features if f.hip_rel < 0.5]  # never upright
    assert estimate_standing(deep, cfg.squat.calibration) is None
    assert segment_reps(deep, cfg.squat.reps, cfg.squat.calibration) == []


def test_detect_view() -> None:
    side = squat_keypoints(SquatSpec(view="side"))
    front = squat_keypoints(SquatSpec(view="front"))
    assert detect_view(side, 0.35, 0.55) == "side"
    assert detect_view(front, 0.35, 0.55) == "front"
