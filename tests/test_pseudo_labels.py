from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest

from formguard.config import ConfigError
from formguard.data.config import PseudoLabelConfig, load_datasets_config
from formguard.data.pseudo_labels import (
    fill_keypoints,
    pseudo_label_image,
    pseudo_label_split,
)
from formguard.data.yolo_pose import (
    PoseLabel,
    format_label,
    label_to_line,
    parse_label_line,
    read_labels,
)
from formguard.keypoints import KP, NUM_KEYPOINTS
from formguard.pose import Detection

W, H = 640, 480
FACE = (KP.NOSE, KP.L_EYE, KP.R_EYE, KP.L_EAR, KP.R_EAR)


def _person_xy(x0: float) -> np.ndarray:
    """A standing person roughly 100 px wide and 300 px tall, left edge at ``x0``."""
    rng = np.random.default_rng(0)
    xy = np.column_stack(
        [x0 + 20 + rng.uniform(0, 60, NUM_KEYPOINTS), np.linspace(110, 390, NUM_KEYPOINTS)]
    )
    return xy


def _penn_style_label(xy: np.ndarray) -> PoseLabel:
    """Body joints labelled, face points unlabelled (as in Penn Action)."""
    vis = np.full(NUM_KEYPOINTS, 2)
    vis[list(FACE)] = 0
    box = np.array([xy[:, 0].min() - 10, 100.0, xy[:, 0].max() + 10, 400.0])
    return parse_label_line(format_label(box, xy, vis, W, H), NUM_KEYPOINTS)


def _detection(xy: np.ndarray, score: float = 0.9, conf: float = 0.9) -> Detection:
    box = np.array([xy[:, 0].min() - 10, 100.0, xy[:, 0].max() + 10, 400.0])
    return Detection(box=box, score=score, keypoints=xy, keypoint_conf=np.full(NUM_KEYPOINTS, conf))


def _cfg() -> PseudoLabelConfig:
    return load_datasets_config().pseudo_labels


def test_fill_keypoints_only_fills_unlabelled_confident_points() -> None:
    xy = _person_xy(100)
    label = _penn_style_label(xy)
    pred = xy + 7.0  # the model disagrees slightly everywhere
    det = _detection(pred)
    det.keypoint_conf[KP.R_EAR] = 0.2  # not confident: stays unlabelled
    det.keypoints[KP.L_EAR] = (-5.0, 200.0)  # outside the image: stays unlabelled

    new, filled = fill_keypoints(label, det, FACE, 0.5, W, H)

    assert filled == 3
    assert new.keypoints[KP.NOSE].tolist() == pytest.approx([pred[0, 0] / W, pred[0, 1] / H, 2])
    assert new.keypoints[KP.R_EAR, 2] == 0 and new.keypoints[KP.L_EAR, 2] == 0
    body = [k for k in range(NUM_KEYPOINTS) if k not in FACE]
    assert np.array_equal(new.keypoints[body], label.keypoints[body])  # labels never change


def test_pseudo_label_image_adds_only_clear_unlabelled_people() -> None:
    xy = _person_xy(100)
    label = _penn_style_label(xy)
    athlete = _detection(xy)
    bystander = _detection(_person_xy(420), score=0.8)
    unsure = _detection(_person_xy(250), score=0.3)  # below min_person_conf
    # a second box on the athlete (IoU ~0.5 with it): neither the same match nor a new person
    duplicate = dataclasses.replace(athlete, box=athlete.box + np.array([25, 0, 25, 0]))

    detections = [athlete, bystander, unsure, duplicate]
    lines, stats = pseudo_label_image([label], detections, W, H, _cfg())

    assert len(lines) == 2 and stats.people_added == 1 and stats.images_with_added_people == 1
    assert stats.persons_matched == 1 and stats.keypoints_filled == len(FACE)
    added = parse_label_line(lines[1], NUM_KEYPOINTS)
    assert added.box[0] * W == pytest.approx((bystander.box[0] + bystander.box[2]) / 2, abs=0.01)
    assert (added.keypoints[:, 2] == 2).all()


def test_unmatched_person_is_kept_unchanged() -> None:
    label = _penn_style_label(_person_xy(100))
    lines, stats = pseudo_label_image([label], [], W, H, _cfg())
    assert lines == [label_to_line(label)] and stats.persons_matched == 0


def test_pseudo_label_split_rewrites_train_and_refuses_test(tmp_path: Path) -> None:
    xy = _person_xy(100)
    for split in ("train", "test"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "images" / split / "a.jpg"), np.zeros((H, W, 3), np.uint8))
        (tmp_path / "labels" / split / "a.txt").write_text(
            label_to_line(_penn_style_label(xy)) + "\n"
        )

    stats = pseudo_label_split(
        tmp_path, "train", lambda frame: [_detection(xy), _detection(_person_xy(420))], _cfg()
    )

    assert stats.images == 1 and stats.people_added == 1
    train = read_labels(tmp_path / "labels" / "train" / "a.txt")
    assert len(train) == 2 and train[0].keypoints[KP.NOSE, 2] == 2
    with pytest.raises(ValueError, match="test"):
        pseudo_label_split(tmp_path, "test", lambda frame: [], _cfg())
    assert len(read_labels(tmp_path / "labels" / "test" / "a.txt")) == 1


def test_pseudo_label_config_validation() -> None:
    cfg = _cfg()
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg, max_overlap_iou=cfg.match_iou)
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg, keypoints=(17,))
