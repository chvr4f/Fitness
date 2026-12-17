"""Zenodo 17558630 "Squat Dataset" (Binus): side-view squat photos in class folders.

Layout: ``train/<class>/*.jpg`` and ``test/<class>/*.jpg`` with classes Good, Bad Back and
Bad Heel (folder capitalisation varies). There are no subject ids, so the authors' own
train/test split is kept. Each image becomes a single-frame sample (``T = 1``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from formguard.config import FormGuardConfig
from formguard.data.config import BinusConfig
from formguard.data.samples import Sample
from formguard.data.sources import Report
from formguard.pose import PoseEstimator

DATASET = "binus"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class BinusImage:
    path: Path
    source: str
    label: str
    split: str  # "train" / "test" / ""


def normalise_class(name: str) -> str:
    """``"Bad_back"`` / ``"Bad Back"`` / ``"bad-back"`` -> ``"bad back"``."""
    return re.sub(r"[\s_\-]+", " ", name).strip().lower()


def discover(raw_dir: Path, cfg: BinusConfig) -> tuple[list[BinusImage], Report]:
    report = Report(DATASET)
    images: list[BinusImage] = []
    unknown: dict[str, int] = {}
    for path in sorted(raw_dir.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name.startswith("._"):
            continue
        cls = normalise_class(path.parent.name)
        if cls not in cfg.labels:
            unknown[cls] = unknown.get(cls, 0) + 1
            continue
        parts = {p.lower() for p in path.relative_to(raw_dir).parts[:-1]}
        split = "test" if "test" in parts else "train" if "train" in parts else ""
        images.append(
            BinusImage(path, path.relative_to(raw_dir).as_posix(), cfg.labels[cls], split)
        )
    for cls, count in sorted(unknown.items()):
        report.problem(f"{count} images in unknown class folder '{cls}' (see binus.labels)")
    report.found = len(images)
    return images, report


def convert(
    images: list[BinusImage],
    fg: FormGuardConfig,
    get_estimator: Callable[[], PoseEstimator],
    report: Report,
    progress: Callable[[str], None] = lambda _: None,
) -> list[Sample]:
    estimator = get_estimator() if images else None
    samples: list[Sample] = []
    for n, image in enumerate(images, 1):
        if n % 250 == 0:
            progress(f"[{n}/{len(images)}]")
        raw_frame = cv2.imread(str(image.path))
        if raw_frame is None:
            report.problem(f"{image.source}: unreadable image")
            continue
        frame = np.asarray(raw_frame, dtype=np.uint8)
        assert estimator is not None
        detections = estimator.detect(frame)
        if not detections:
            report.problem(f"{image.source}: no person detected")
            continue
        person = max(detections, key=lambda d: d.area)
        height = frame.shape[0]
        conf = person.keypoint_conf
        kp = person.keypoints / height
        kp[conf < fg.pose.kpt_conf] = np.nan
        samples.append(
            Sample(
                keypoints=kp[None].astype(np.float32),
                visibility=conf[None].astype(np.float32),
                label=image.label,
                dataset=DATASET,
                subject_id="",
                view="side",
                source=image.source,
                rep_index=0,
                fps=0.0,
                source_frames=1,
                split=image.split,
            )
        )
    report.used = len(samples)
    return samples
