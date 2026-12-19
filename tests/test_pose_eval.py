from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from datafakes import write_jpg
from synth import SquatSpec, default_conf, detection, pose_at

from formguard.config import ConfigError
from formguard.data.yolo_pose import (
    ManifestRow,
    PoseLabel,
    format_label,
    write_labels,
    write_manifest,
)
from formguard.keypoints import KP, NUM_KEYPOINTS
from formguard.pose import Detection
from formguard.pose_eval import (
    LabelledPerson,
    PoseEvaluation,
    evaluate_split,
    feature_errors,
    match_detections,
    normalised_errors,
    paired_bootstrap,
    person_from_label,
)
from formguard.pose_finetune import (
    choose_share,
    load_finetune_config,
    mix_weights,
    pick_device,
    resolved_dataset_yaml,
)


def _person(kp: np.ndarray) -> LabelledPerson:
    lo, hi = kp.min(axis=0), kp.max(axis=0)
    return LabelledPerson(
        box=np.array([lo[0], lo[1], hi[0], hi[1]]),
        keypoints=kp.copy(),
        labelled=np.ones(NUM_KEYPOINTS, dtype=bool),
    )


def test_person_from_normalised_label() -> None:
    kp = np.zeros((NUM_KEYPOINTS, 3))
    kp[KP.L_KNEE] = (0.5, 0.25, 2)
    label = PoseLabel(cls=0, box=np.array([0.5, 0.5, 0.2, 0.4]), keypoints=kp)
    person = person_from_label(label, width=200, height=100)
    assert person.box.tolist() == pytest.approx([80.0, 30.0, 120.0, 70.0])
    assert person.keypoints[KP.L_KNEE].tolist() == pytest.approx([100.0, 25.0])
    assert person.labelled.sum() == 1 and np.isnan(person.keypoints[KP.NOSE]).all()


def test_matching_is_one_to_one_by_iou() -> None:
    a = _person(pose_at(SquatSpec(), 0.0))
    b = _person(pose_at(SquatSpec(), 0.0) + np.array([600.0, 0.0]))
    det_b = detection(b.keypoints)
    det_a = detection(a.keypoints)
    far = detection(a.keypoints + np.array([2000.0, 0.0]))
    assert match_detections([a, b], [far, det_b, det_a], 0.5) == [det_a, det_b]
    assert match_detections([a], [far], 0.5) == [None]


def test_normalised_errors_and_misses() -> None:
    person = _person(pose_at(SquatSpec(), 0.0))
    shifted = person.keypoints + np.array([0.0, 0.05 * person.scale])
    conf = default_conf()
    conf[KP.L_WRIST] = 0.0  # not predicted
    det = Detection(person.box, 0.9, shifted, conf)
    err = normalised_errors(person, det)
    assert err[KP.L_KNEE] == pytest.approx(0.05)
    assert math.isinf(err[KP.L_WRIST])
    assert np.isinf(normalised_errors(person, None)).all()


def test_pck_detection_rate_and_groups() -> None:
    person = _person(pose_at(SquatSpec(), 0.0))
    good = detection(person.keypoints + 0.02 * person.scale)  # ~0.028 x scale off
    ev = PoseEvaluation(min_iou=0.5)
    ev.add([person], [good], "penn_action/squat")
    ev.add([person], [], "penn_action/pushup")  # missed person
    summary = ev.summary()
    assert summary["all"]["persons"] == 2
    assert summary["all"]["detection_rate"] == pytest.approx(0.5)
    assert summary["penn_action/squat"]["pck@0.05"] == pytest.approx(1.0)
    assert summary["penn_action/squat"]["pck@0.05_per_keypoint"]["l_knee"] == 1.0
    assert summary["penn_action/pushup"]["pck@0.2"] == 0.0
    assert summary["all"]["pck@0.1"] == pytest.approx(0.5)


def test_feature_errors_measure_rule_angles() -> None:
    truth = pose_at(SquatSpec(), 1.0)
    person = _person(truth)
    assert all(
        e == pytest.approx(0.0)
        for v in feature_errors(person, detection(truth)).values()
        for e in v
    )
    bent = truth.copy()
    bent[KP.L_ANKLE] = truth[KP.L_KNEE] + np.array([0.0, 100.0])  # shin forced vertical
    errors = feature_errors(person, detection(bent))
    assert max(errors["knee_angle"]) == pytest.approx(SquatSpec().shin_deg, abs=0.5)
    assert set(errors) >= {"elbow_angle", "knee_angle", "hip_angle", "trunk_lean", "hip_rel"}


def test_finetune_config_and_resolved_dataset(tmp_path: Path) -> None:
    cfg = load_finetune_config()
    assert {"full", "frozen", "labels_only"} <= set(cfg.variants)
    for v in cfg.variants.values():  # every variant's dataset definition exists
        assert resolved_dataset_yaml(v.data, tmp_path).exists()
    args = cfg.train_args("frozen", tmp_path / "d.yaml")
    assert args["freeze"] == cfg.variants["frozen"].freeze and args["name"] == "frozen"
    assert cfg.train_args("full", tmp_path / "d.yaml")["freeze"] is None
    resolved = resolved_dataset_yaml("configs/gym_pose.yaml", tmp_path)
    data = yaml.safe_load(resolved.read_text())
    assert Path(data["path"]).is_absolute() and data["kpt_shape"] == [17, 3]

    bad = tmp_path / "bad.yaml"
    bad.write_text("train: images/train\n")
    with pytest.raises(ConfigError):
        resolved_dataset_yaml(bad, tmp_path)


def test_pick_device(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    assert pick_device("cpu") == "cpu" and pick_device("0") == "0"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pick_device("auto") == "0"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device("auto") == "cpu"


def test_paired_bootstrap_resamples_videos() -> None:
    base = {str(v): [50, 100] for v in range(20)}
    better = {str(v): [70 if v % 2 else 60, 100] for v in range(20)}
    diff, low, high = paired_bootstrap(base, better)
    assert diff == pytest.approx(0.15) and 0.10 < low < diff < high < 0.20
    assert paired_bootstrap(base, base) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):  # different videos cannot be compared
        paired_bootstrap(base, {"other": [1, 2]})


def test_evaluate_split_reads_groups_and_videos(tmp_path: Path) -> None:
    kp = pose_at(SquatSpec(), 0.0)
    person = _person(kp)
    rows = []
    for name, video in (("a", "v1"), ("b", "v1"), ("c", "v2")):
        image = tmp_path / "images" / "test" / f"{name}.jpg"
        write_jpg(image)
        h, w = cv2.imread(str(image)).shape[:2]
        line = format_label(person.box, kp, np.full(NUM_KEYPOINTS, 2), w, h)
        write_labels(tmp_path / "labels" / "test" / f"{name}.txt", [line])
        rows.append(ManifestRow(f"images/test/{name}.jpg", "test", "penn", "squat", video))
    write_manifest(tmp_path / "manifest.csv", rows)
    data = tmp_path / "d.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path), "test": "images/test"}))
    summary, ms = evaluate_split(lambda frame: [detection(kp)], data, "test", "x", 0.5)
    assert summary["penn/squat"]["pck@0.1"] == 1.0 and ms >= 0
    per_video = summary["all"]["pck@0.1_per_video"]
    assert {v: n[1] for v, n in per_video.items()} == {"v1": 34, "v2": 17}


def test_mix_weights_and_choice_of_share() -> None:
    import torch

    base = {"w": torch.zeros(2), "steps": torch.tensor(1)}
    tuned = {"w": torch.ones(2), "steps": torch.tensor(9)}
    mixed = mix_weights(base, tuned, 0.7)
    assert mixed["w"].tolist() == pytest.approx([0.7, 0.7]) and int(mixed["steps"]) == 9
    with pytest.raises(ValueError):
        mix_weights(base, {"w": torch.ones(2)}, 0.5)

    val = {0.3: 0.85, 0.5: 0.895, 0.7: 0.91}
    assert choose_share(val, tuned_pck=0.90, max_loss=0.01) == 0.5  # smallest that is good enough
    assert choose_share({0.3: 0.5}, tuned_pck=0.90, max_loss=0.01) == 1.0
