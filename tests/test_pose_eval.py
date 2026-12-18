from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from synth import SquatSpec, default_conf, detection, pose_at

from formguard.config import ConfigError
from formguard.data.yolo_pose import PoseLabel
from formguard.keypoints import KP, NUM_KEYPOINTS
from formguard.pose import Detection
from formguard.pose_eval import (
    LabelledPerson,
    PoseEvaluation,
    feature_errors,
    match_detections,
    normalised_errors,
    person_from_label,
)
from formguard.pose_finetune import load_finetune_config, pick_device, resolved_dataset_yaml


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
