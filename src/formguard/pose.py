"""Pose model loading, inference and main-person selection."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formguard.config import REPO_ROOT, PoseConfig
from formguard.keypoints import NUM_KEYPOINTS

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Detection:
    """One detected person."""

    box: FloatArray  # (4,) x1, y1, x2, y2 in pixels
    score: float
    keypoints: FloatArray  # (17, 2) x, y in pixels
    keypoint_conf: FloatArray  # (17,) confidence in [0, 1]

    @property
    def area(self) -> float:
        return box_area(self.box)


def box_area(box: FloatArray) -> float:
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def box_iou(a: FloatArray, b: FloatArray) -> float:
    """Intersection over union of two xyxy boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = box_area(a) + box_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


class MainPersonTracker:
    """Chooses the athlete in each frame.

    Keeps following the previously chosen person while their box overlaps (IoU >= keep_iou),
    so someone walking through the background does not steal the analysis. Otherwise (first
    frame, or the athlete was lost) it picks the largest person in view.
    """

    def __init__(self, keep_iou: float, max_lost_frames: int) -> None:
        self._keep_iou = keep_iou
        self._max_lost = max_lost_frames
        self.reset()

    def reset(self) -> None:
        self._box: FloatArray | None = None
        self._lost = 0

    def update(self, detections: Sequence[Detection]) -> tuple[Detection | None, bool]:
        """Return ``(main person or None, True if it is a newly acquired person)``."""
        if not detections:
            self._lost += 1
            if self._lost > self._max_lost:
                self._box = None
            return None, False
        self._lost = 0

        if self._box is not None:
            prev = self._box
            best = max(detections, key=lambda d: box_iou(prev, d.box))
            if box_iou(prev, best.box) >= self._keep_iou:
                self._box = best.box
                return best, False

        chosen = max(detections, key=lambda d: d.area)
        self._box = chosen.box
        return chosen, True


def _resolve_model_path(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else REPO_ROOT / path


def load_pose_model(primary: str, fallback: str) -> tuple[Any, str]:
    """Load a YOLO pose model, downloading official weights on first use.

    Tries ``primary`` first (YOLO26n-pose) and falls back to ``fallback`` (YOLO11n-pose) if
    it cannot be downloaded or loaded. Returns ``(model, path_used)``.
    """
    from ultralytics import YOLO  # heavy import: keep it out of module import time

    errors: list[str] = []
    for candidate in dict.fromkeys((primary, fallback)):
        path = _resolve_model_path(candidate)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            model = YOLO(str(path))
        except Exception as exc:  # noqa: BLE001 - any download/load failure means "try next"
            log.warning("Could not load pose model %s: %s", path, exc)
            errors.append(f"{path.name}: {exc}")
            continue
        if model.task != "pose":
            errors.append(f"{path.name}: task is {model.task!r}, expected 'pose'")
            continue
        return model, str(path)
    raise RuntimeError("No pose model could be loaded. " + "; ".join(errors))


def detections_from_result(result: Any) -> list[Detection]:
    """Convert one Ultralytics ``Results`` object into :class:`Detection` objects."""
    boxes, keypoints = result.boxes, result.keypoints
    if boxes is None or keypoints is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy().astype(np.float64)
    scores = boxes.conf.cpu().numpy().astype(np.float64)
    xy = keypoints.xy.cpu().numpy().astype(np.float64)
    if xy.ndim != 3 or xy.shape[1] != NUM_KEYPOINTS:
        raise ValueError(f"Expected {NUM_KEYPOINTS} keypoints per person, got shape {xy.shape}")
    if keypoints.conf is not None:
        conf = keypoints.conf.cpu().numpy().astype(np.float64)
    else:
        conf = np.ones(xy.shape[:2], dtype=np.float64)
    # Ultralytics can report invisible points as (0, 0): treat them as missing.
    conf = np.where(np.all(xy == 0.0, axis=2), 0.0, conf)
    return [
        Detection(box=xyxy[i], score=float(scores[i]), keypoints=xy[i], keypoint_conf=conf[i])
        for i in range(len(xyxy))
    ]


class PoseEstimator:
    """Ultralytics YOLO pose model (17 COCO keypoints) with the project's settings."""

    def __init__(self, cfg: PoseConfig) -> None:
        self._cfg = cfg
        self.model, self.model_path = load_pose_model(cfg.model, cfg.fallback_model)

    @property
    def model_name(self) -> str:
        return Path(self.model_path).stem

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        """Run the model on one BGR frame and return every detected person."""
        results = self.model.predict(
            frame,
            imgsz=self._cfg.imgsz,
            conf=self._cfg.det_conf,
            max_det=self._cfg.max_det,
            device=self._cfg.device,
            verbose=False,
        )
        return detections_from_result(results[0])

    def warmup(self, height: int = 720, width: int = 1280) -> None:
        """Run one dummy inference so the first real frame is not slow."""
        self.detect(np.zeros((height, width, 3), dtype=np.uint8))
