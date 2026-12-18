"""Fill gaps in pose labels with the pretrained model's predictions (train/val splits only).

Penn Action labels 13 body joints of one person per frame. Ultralytics trains each keypoint's
confidence towards "labelled or not" and every unlabelled person towards "background", so
fine-tuning on those labels as they are teaches the model two wrong things:

* faces have no keypoints (Penn has no nose/eye/ear labels), and
* bystanders and spotters are not people (only the athlete is labelled).

Before training, the pretrained model is run on every train/val image and

* unlabelled keypoints of a labelled person (by default the face points) are filled from the
  matching detection where its confidence is high, and
* confident detections that overlap no labelled person are added as extra people.

Existing labels are never changed. The test split is never pseudo-labelled: it is scored against
the real labels only.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from formguard.data.config import PseudoLabelConfig
from formguard.data.yolo_pose import (
    PoseLabel,
    format_label,
    label_to_line,
    read_labels,
    write_labels,
)
from formguard.pose import Detection, box_iou
from formguard.pose_eval import match_detections, person_from_label

#: Splits that may be pseudo-labelled. The test split is excluded on purpose.
PSEUDO_LABEL_SPLITS = ("train", "val")

Detector = Callable[[NDArray[np.uint8]], list[Detection]]


@dataclass
class PseudoLabelStats:
    images: int = 0
    persons: int = 0  # labelled people in those images
    persons_matched: int = 0  # ... with a detection of the same person
    keypoints_filled: int = 0
    people_added: int = 0
    images_with_added_people: int = 0

    def merge(self, other: PseudoLabelStats) -> None:
        for f in dataclasses.fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    def summary(self) -> str:
        return (
            f"{self.images} images: {self.persons_matched}/{self.persons} labelled people "
            f"matched, {self.keypoints_filled} keypoints filled, {self.people_added} unlabelled "
            f"people added (in {self.images_with_added_people} images)"
        )


def _inside(xy: NDArray[np.float64], width: int, height: int) -> NDArray[np.bool_]:
    return (
        np.all(np.isfinite(xy), axis=-1)
        & (xy[..., 0] >= 0)
        & (xy[..., 1] >= 0)
        & (xy[..., 0] < width)
        & (xy[..., 1] < height)
    )


def fill_keypoints(
    label: PoseLabel,
    detection: Detection,
    indices: Sequence[int],
    min_conf: float,
    width: int,
    height: int,
) -> tuple[PoseLabel, int]:
    """Copy confident predicted keypoints into the label's *unlabelled* ``indices``.

    Returns the new label and the number of keypoints filled. Labelled points are kept as they
    are; filled points get COCO visibility 2.
    """
    kp = label.keypoints.copy()
    ok = _inside(detection.keypoints, width, height) & (detection.keypoint_conf >= min_conf)
    filled = 0
    for k in indices:
        if kp[k, 2] > 0 or not ok[k]:
            continue
        x, y = detection.keypoints[k]
        kp[k] = (x / width, y / height, 2.0)
        filled += 1
    return dataclasses.replace(label, keypoints=kp), filled


def label_from_detection(detection: Detection, min_conf: float, width: int, height: int) -> str:
    """Label line for a detected person: its box and its confident keypoints."""
    box = detection.box.astype(np.float64).copy()
    box[[0, 2]] = np.clip(box[[0, 2]], 0.0, width - 1.0)
    box[[1, 3]] = np.clip(box[[1, 3]], 0.0, height - 1.0)
    ok = _inside(detection.keypoints, width, height) & (detection.keypoint_conf >= min_conf)
    visibility = np.where(ok, 2, 0).astype(np.int64)
    return format_label(box, detection.keypoints, visibility, width, height)


def pseudo_label_image(
    labels: Sequence[PoseLabel],
    detections: Sequence[Detection],
    width: int,
    height: int,
    cfg: PseudoLabelConfig,
) -> tuple[list[str], PseudoLabelStats]:
    """Label lines for one image: the existing people (gaps filled) plus unlabelled people."""
    stats = PseudoLabelStats(images=1, persons=len(labels))
    persons = [person_from_label(lb, width, height) for lb in labels]
    matches = match_detections(persons, detections, cfg.match_iou)
    lines: list[str] = []
    for label, det in zip(labels, matches, strict=True):
        if det is not None:
            stats.persons_matched += 1
            label, filled = fill_keypoints(
                label, det, cfg.keypoints, cfg.min_kpt_conf, width, height
            )
            stats.keypoints_filled += filled
        lines.append(label_to_line(label))
    matched_ids = {id(d) for d in matches if d is not None}
    for det in detections:
        if id(det) in matched_ids or det.score < cfg.min_person_conf:
            continue
        overlap = max((box_iou(det.box, p.box) for p in persons), default=0.0)
        if overlap > cfg.max_overlap_iou:
            continue  # probably the labelled person again (or too ambiguous to add)
        lines.append(label_from_detection(det, cfg.min_kpt_conf, width, height))
        stats.people_added += 1
    stats.images_with_added_people = int(stats.people_added > 0)
    return lines, stats


def pseudo_label_split(
    root: Path, split: str, detect: Detector, cfg: PseudoLabelConfig
) -> PseudoLabelStats:
    """Rewrite the label files of ``root/labels/<split>`` in place (train/val only)."""
    if split not in PSEUDO_LABEL_SPLITS:
        raise ValueError(f"refusing to pseudo-label the {split!r} split")
    total = PseudoLabelStats()
    for image_path in sorted((root / "images" / split).glob("*.jpg")):
        label_path = root / "labels" / split / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        lines, stats = pseudo_label_image(
            read_labels(label_path), detect(np.asarray(frame, dtype=np.uint8)), width, height, cfg
        )
        write_labels(label_path, lines)
        total.merge(stats)
    return total
