"""Pose-model evaluation on a YOLO-pose dataset split, in the terms FormGuard cares about.

OKS-based mAP comes from Ultralytics' own validator (see ``scripts/eval_pose.py``). This module
adds metrics for an app that follows one athlete and turns keypoints into angles:

- **detection rate**: the labelled person is found (a predicted box with IoU >= ``min_iou``);
- **PCK@a**: a labelled keypoint counts as correct if the prediction is within
  ``a * max(box width, box height)`` of the label (the convention used for Penn Action).
  Missed people count as wrong for all their keypoints. "Usable" PCK also requires the model's
  keypoint confidence to reach the live pipeline's ``kpt_conf``, because FormGuard drops less
  confident keypoints;
- **feature errors**: the joint angles and depth ratios the rules use (elbow, knee and hip
  angles, trunk lean, ``hip_rel``, ``shoulder_rel``), computed from predicted vs labelled
  keypoints, per body side.

Everything is broken down by group (e.g. the exercise) when a manifest is available. Frames of one
video are not independent, so confidence intervals resample whole videos (``paired_bootstrap``).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from formguard.data.yolo_pose import MANIFEST_NAME, PoseLabel, read_labels, read_manifest
from formguard.features import angle_deg, height_ratio, inclination_deg
from formguard.keypoints import KP, NUM_KEYPOINTS
from formguard.pose import Detection, box_iou

FloatArray = NDArray[np.float64]
NAN = float("nan")

PCK_ALPHAS = (0.05, 0.1, 0.2)
ALL_GROUP = "all"
MIN_LABELLED = 4  # people with fewer labelled keypoints are skipped (too small / cropped)


@dataclass(frozen=True)
class LabelledPerson:
    """One annotated person, in pixels."""

    box: FloatArray  # (4,) x1, y1, x2, y2
    keypoints: FloatArray  # (17, 2), NaN where not labelled
    labelled: NDArray[np.bool_]  # (17,) COCO visibility > 0

    @property
    def scale(self) -> float:
        """PCK normaliser: the longer side of the person box."""
        return float(max(self.box[2] - self.box[0], self.box[3] - self.box[1]))


def person_from_label(label: PoseLabel, width: int, height: int) -> LabelledPerson:
    """Convert a normalised YOLO-pose label into pixel coordinates."""
    cx, cy, w, h = label.box
    box = np.array(
        [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]
    )
    labelled = label.keypoints[:, 2] > 0
    xy = label.keypoints[:, :2] * np.array([width, height], dtype=np.float64)
    xy[~labelled] = np.nan
    return LabelledPerson(box=box, keypoints=xy, labelled=labelled)


def match_detections(
    persons: Sequence[LabelledPerson], detections: Sequence[Detection], min_iou: float
) -> list[Detection | None]:
    """Greedy one-to-one matching of labelled people to detections by box IoU."""
    pairs = sorted(
        (
            (box_iou(p.box, d.box), i, j)
            for i, p in enumerate(persons)
            for j, d in enumerate(detections)
        ),
        reverse=True,
    )
    matched: list[Detection | None] = [None] * len(persons)
    used: set[int] = set()
    for iou, i, j in pairs:
        if iou < min_iou:
            break
        if matched[i] is None and j not in used:
            matched[i] = detections[j]
            used.add(j)
    return matched


def normalised_errors(person: LabelledPerson, detection: Detection | None) -> FloatArray:
    """Per-keypoint distance / person scale. NaN = not labelled; inf = labelled but missed."""
    err = np.full(NUM_KEYPOINTS, np.nan)
    if detection is None:
        err[person.labelled] = np.inf
        return err
    pred = detection.keypoints
    predicted = (detection.keypoint_conf > 0) & np.all(np.isfinite(pred), axis=1)
    dist = np.linalg.norm(pred - person.keypoints, axis=1) / max(person.scale, 1e-6)
    err[person.labelled] = np.where(predicted[person.labelled], dist[person.labelled], np.inf)
    return err


# --------------------------------------------------------------------------- rule features

#: (shoulder, elbow, wrist, hip, knee, ankle) per body side.
_SIDES = (
    (KP.L_SHOULDER, KP.L_ELBOW, KP.L_WRIST, KP.L_HIP, KP.L_KNEE, KP.L_ANKLE),
    (KP.R_SHOULDER, KP.R_ELBOW, KP.R_WRIST, KP.R_HIP, KP.R_KNEE, KP.R_ANKLE),
)


@dataclass(frozen=True)
class FeatureSpec:
    """A per-side quantity the rules use, and the joints it needs."""

    unit: str
    joints: tuple[int, ...]  # positions in a _SIDES tuple
    compute: Callable[[FloatArray, tuple[int, ...]], float]


def _pts(kp: FloatArray, side: tuple[int, ...], idx: tuple[int, ...]) -> list[FloatArray]:
    return [kp[side[i]] for i in idx]


FEATURES: dict[str, FeatureSpec] = {
    "elbow_angle": FeatureSpec("deg", (0, 1, 2), lambda kp, s: angle_deg(*_pts(kp, s, (0, 1, 2)))),
    "knee_angle": FeatureSpec("deg", (3, 4, 5), lambda kp, s: angle_deg(*_pts(kp, s, (3, 4, 5)))),
    "hip_angle": FeatureSpec("deg", (0, 3, 4), lambda kp, s: angle_deg(*_pts(kp, s, (0, 3, 4)))),
    "trunk_lean": FeatureSpec("deg", (0, 3), lambda kp, s: inclination_deg(*_pts(kp, s, (3, 0)))),
    "hip_rel": FeatureSpec("ratio", (3, 4, 5), lambda kp, s: height_ratio(*_pts(kp, s, (3, 4, 5)))),
    "shoulder_rel": FeatureSpec(
        "ratio", (0, 1, 2), lambda kp, s: height_ratio(*_pts(kp, s, (0, 1, 2)))
    ),
}


def feature_errors(person: LabelledPerson, detection: Detection | None) -> dict[str, list[float]]:
    """Absolute error of each rule feature (per body side) where the label defines it."""
    out: dict[str, list[float]] = defaultdict(list)
    if detection is None:
        return out
    pred = np.where((detection.keypoint_conf > 0)[:, None], detection.keypoints, np.nan)
    for side in _SIDES:
        for name, spec in FEATURES.items():
            if not all(person.labelled[side[i]] for i in spec.joints):
                continue
            truth = spec.compute(person.keypoints, side)
            guess = spec.compute(pred, side)
            if math.isfinite(truth) and math.isfinite(guess):
                out[name].append(abs(guess - truth))
    return out


# --------------------------------------------------------------------------- accumulation


class PoseEvaluation:
    """Collects per-person results over a dataset split and summarises them."""

    def __init__(self, min_iou: float = 0.5, usable_conf: float = 0.5) -> None:
        self.min_iou = min_iou
        self.usable_conf = usable_conf
        self._persons: dict[str, int] = defaultdict(int)
        self._found: dict[str, int] = defaultdict(int)
        self._errors: dict[str, list[FloatArray]] = defaultdict(list)
        self._usable: dict[str, list[NDArray[np.bool_]]] = defaultdict(list)
        self._features: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._videos: dict[str, list[str]] = defaultdict(list)

    def add(
        self,
        persons: Sequence[LabelledPerson],
        detections: Sequence[Detection],
        group: str,
        video: str = "",
    ) -> None:
        for person, det in zip(
            persons, match_detections(persons, detections, self.min_iou), strict=True
        ):
            err = normalised_errors(person, det)
            conf_ok = (
                det.keypoint_conf >= self.usable_conf
                if det is not None
                else np.zeros(NUM_KEYPOINTS, dtype=bool)
            )
            feats = feature_errors(person, det)
            for g in (ALL_GROUP, group):
                self._persons[g] += 1
                self._found[g] += det is not None
                self._errors[g].append(err)
                self._usable[g].append(conf_ok)
                self._videos[g].append(video)
                for name, values in feats.items():
                    self._features[g][name].extend(values)

    @property
    def groups(self) -> list[str]:
        return [ALL_GROUP, *sorted(g for g in self._persons if g != ALL_GROUP)]

    def summary(self, alphas: Sequence[float] = PCK_ALPHAS) -> dict[str, Any]:
        """Nested dict: group -> metrics (JSON-serialisable)."""
        return {g: self._group_summary(g, alphas) for g in self.groups}

    def _group_summary(self, group: str, alphas: Sequence[float]) -> dict[str, Any]:
        errors = np.array(self._errors[group]).reshape(-1, NUM_KEYPOINTS)
        usable = np.array(self._usable[group]).reshape(-1, NUM_KEYPOINTS)
        labelled = np.isfinite(errors) | np.isinf(errors)
        out: dict[str, Any] = {
            "persons": self._persons[group],
            "detection_rate": self._found[group] / max(self._persons[group], 1),
        }
        for a in alphas:
            hits = labelled & (errors <= a)
            out[f"pck@{a}"] = _ratio(hits.sum(), labelled.sum())
            out[f"pck@{a}_per_keypoint"] = {
                KP(k).name.lower(): _ratio(hits[:, k].sum(), labelled[:, k].sum())
                for k in range(NUM_KEYPOINTS)
                if labelled[:, k].any()
            }
        out["pck@0.1_per_video"] = _hits_per_video(
            labelled & (errors <= 0.1), labelled, self._videos[group]
        )
        usable_hits = labelled & (errors <= 0.1) & usable
        out["usable_pck@0.1"] = _ratio(usable_hits.sum(), labelled.sum())
        out["features"] = {
            name: {
                "unit": FEATURES[name].unit,
                "n": len(values),
                "mae": float(np.mean(values)) if values else NAN,
                "median": float(np.median(values)) if values else NAN,
            }
            for name, values in self._features[group].items()
        }
        return out


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else NAN


def _hits_per_video(
    hits: NDArray[np.bool_], labelled: NDArray[np.bool_], videos: Sequence[str]
) -> dict[str, list[int]]:
    """``{video: [correct keypoints, labelled keypoints]}`` (people without video id left out)."""
    out: dict[str, list[int]] = {}
    for h, n, video in zip(hits.sum(axis=1), labelled.sum(axis=1), videos, strict=True):
        if video:
            entry = out.setdefault(video, [0, 0])
            entry[0] += int(h)
            entry[1] += int(n)
    return out


def paired_bootstrap(
    base: Mapping[str, Sequence[int]],
    other: Mapping[str, Sequence[int]],
    samples: int = 5000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """PCK of ``other`` minus ``base`` with a 95 % confidence interval.

    Both are ``pck@0.1_per_video`` tables of the same labelled videos. Whole videos are
    resampled, because the frames of one video are near-copies of each other.
    """
    if set(base) != set(other) or not base:
        raise ValueError("both models must be evaluated on the same (non-empty) set of videos")
    videos = sorted(base)
    table = np.array([(base[v][0], other[v][0], base[v][1]) for v in videos], dtype=np.float64)
    rng = np.random.default_rng(seed)
    totals = table[rng.integers(0, len(videos), (samples, len(videos)))].sum(axis=1)
    diffs = (totals[:, 1] - totals[:, 0]) / np.maximum(totals[:, 2], 1)
    whole = table.sum(axis=0)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float((whole[1] - whole[0]) / max(whole[2], 1)), float(low), float(high)


# --------------------------------------------------------------------------- dataset splits


def image_list(data_yaml: Path, split: str) -> tuple[Path, list[Path]]:
    """Dataset root and image paths of a split (a folder or a .txt list, as Ultralytics allows)."""
    data = yaml.safe_load(data_yaml.read_text())
    root = Path(data["path"])
    entry = root / data[split]
    if entry.suffix == ".txt":
        lines = [ln.strip() for ln in entry.read_text().splitlines() if ln.strip()]
        return root, [(root / ln).resolve() for ln in lines]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return root, sorted(p for p in entry.rglob("*") if p.suffix.lower() in exts)


def label_path_for(image: Path) -> Path:
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def evaluate_split(
    detect: Callable[[NDArray[np.uint8]], list[Detection]],
    data_yaml: Path,
    split: str,
    default_group: str,
    usable_conf: float,
    limit: int = 0,
) -> tuple[dict[str, Any], float]:
    """Run ``detect`` on a split: (metrics per group, median inference time in ms)."""
    root, images = image_list(data_yaml, split)
    sources: dict[str, tuple[str, str]] = {}  # image -> (group, video)
    if (root / MANIFEST_NAME).exists():
        sources = {
            r.image: (f"{r.source}/{r.group}", r.video) for r in read_manifest(root / MANIFEST_NAME)
        }
    evaluation = PoseEvaluation(min_iou=0.5, usable_conf=usable_conf)
    times: list[float] = []
    for image_path in images:
        label_file = label_path_for(image_path)
        if not label_file.exists():
            continue  # no labelled person in this image
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        persons = [
            person_from_label(lb, w, h)
            for lb in read_labels(label_file)
            if int((lb.keypoints[:, 2] > 0).sum()) >= MIN_LABELLED
        ]
        if not persons:
            continue
        start = time.perf_counter()
        detections = detect(np.asarray(frame, dtype=np.uint8))
        times.append((time.perf_counter() - start) * 1000.0)
        rel = image_path.relative_to(root).as_posix() if image_path.is_relative_to(root) else ""
        group, video = sources.get(rel, (default_group, ""))
        evaluation.add(persons, detections, group, video)
        if limit and len(times) >= limit:
            break
    return evaluation.summary(), float(np.median(times)) if times else math.nan


def pck_table(summary: Mapping[str, Any], alpha: float) -> dict[str, float]:
    """Per-keypoint PCK at ``alpha`` from one group's summary."""
    return dict(summary[f"pck@{alpha}_per_keypoint"])
