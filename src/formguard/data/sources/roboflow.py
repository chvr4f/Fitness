"""Roboflow Universe ``workout_pose-46fqd`` exported in "YOLOv8 Pose" format.

Expected layout (Roboflow's standard export)::

    data.yaml                      (kpt_shape, flip_idx, names)
    train/images, train/labels
    valid/images, valid/labels
    test/images,  test/labels

If the export already uses the COCO-17 keypoint order it is copied as-is; otherwise
``roboflow.keypoint_map`` in ``configs/datasets.yaml`` must say how to reorder it. All classes
become class 0 ("person").
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from formguard.data.config import RoboflowConfig
from formguard.data.sources import Report
from formguard.data.yolo_pose import (
    ManifestRow,
    label_to_line,
    read_labels,
    remap_label,
    write_labels,
)
from formguard.keypoints import FLIP_IDX, NUM_KEYPOINTS

DATASET = "roboflow"
SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class RoboflowExport:
    root: Path
    num_keypoints: int
    dims: int
    mapping: tuple[int, ...]
    splits: dict[str, Path]  # our split name -> export split folder
    meta: dict[str, Any]


def discover(raw_dir: Path, cfg: RoboflowConfig) -> tuple[RoboflowExport | None, Report]:
    report = Report(DATASET)
    yamls = sorted(raw_dir.rglob("data.yaml"))
    if not yamls:
        report.problem("data.yaml not found: export the dataset in 'YOLOv8 Pose' format")
        return None, report
    root = yamls[0].parent
    meta = yaml.safe_load(yamls[0].read_text()) or {}
    kpt_shape = meta.get("kpt_shape")
    if not (isinstance(kpt_shape, list) and len(kpt_shape) == 2):
        report.problem("data.yaml has no kpt_shape: this is not a keypoint (pose) export")
        return None, report
    num_keypoints, dims = int(kpt_shape[0]), int(kpt_shape[1])
    report.notes.append(f"kpt_shape {kpt_shape}, classes {meta.get('names')}")

    if cfg.keypoint_map:
        mapping = cfg.keypoint_map
        if max(mapping) >= num_keypoints:
            report.problem(f"roboflow.keypoint_map refers to keypoint >= {num_keypoints}")
            return None, report
    elif num_keypoints == NUM_KEYPOINTS:
        mapping = tuple(range(NUM_KEYPOINTS))
        flip = meta.get("flip_idx")
        if flip is not None and list(flip) != list(FLIP_IDX):
            report.problem(
                f"flip_idx {flip} differs from COCO-17 {list(FLIP_IDX)}: the keypoint order is "
                "probably not COCO. Set roboflow.keypoint_map in configs/datasets.yaml"
            )
            return None, report
    else:
        report.problem(
            f"export has {num_keypoints} keypoints, not 17: set roboflow.keypoint_map "
            "(17 source indices in COCO order, -1 = missing) in configs/datasets.yaml"
        )
        return None, report

    splits = {
        SPLIT_NAMES[d.name.lower()]: d
        for d in sorted(root.iterdir())
        if d.is_dir() and d.name.lower() in SPLIT_NAMES and (d / "labels").is_dir()
    }
    if not splits:
        report.problem(f"no train/valid/test folders with labels/ under {root}")
        return None, report
    report.found = sum(len(list((d / "labels").glob("*.txt"))) for d in splits.values())
    export = RoboflowExport(root, num_keypoints, dims, mapping, splits, meta)
    return export, report


def _image_for(label: Path) -> Path | None:
    images_dir = label.parent.parent / "images"
    for ext in IMAGE_EXTENSIONS:
        for candidate in (
            images_dir / f"{label.stem}{ext}",
            images_dir / f"{label.stem}{ext.upper()}",
        ):
            if candidate.exists():
                return candidate
    return None


def _class_name(meta: dict[str, Any], cls: int) -> str:
    names = meta.get("names")
    if isinstance(names, list) and 0 <= cls < len(names):
        return str(names[cls])
    if isinstance(names, dict):
        return str(names.get(cls, cls))
    return str(cls)


def convert_to_yolo(
    export: RoboflowExport,
    out_root: Path,
    report: Report,
    manifest: list[ManifestRow] | None = None,
) -> dict[str, int]:
    """Copy images and COCO-ordered labels into ``out_root/{images,labels}/{split}``.

    Each written image is also appended to ``manifest`` (if given), grouped by its original
    Roboflow class (e.g. the exercise).
    """
    counts = {"train": 0, "val": 0, "test": 0}
    for split, folder in export.splits.items():
        for label_path in sorted((folder / "labels").glob("*.txt")):
            image = _image_for(label_path)
            if image is None:
                report.problem(f"{label_path.name}: image not found")
                continue
            try:
                labels = read_labels(label_path, export.num_keypoints, export.dims)
            except ValueError as exc:
                report.problem(f"{label_path.name}: {exc}")
                continue
            lines = [label_to_line(remap_label(lb, export.mapping)) for lb in labels]
            name = f"rf_{label_path.stem}"
            dst = out_root / "images" / split / f"{name}{image.suffix.lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dst)
            write_labels(out_root / "labels" / split / f"{name}.txt", lines)
            counts[split] += 1
            if manifest is not None:
                group = _class_name(export.meta, labels[0].cls) if labels else ""
                image_rel = f"images/{split}/{dst.name}"
                manifest.append(ManifestRow(image_rel, split, DATASET, group, ""))
    report.used = sum(counts.values())
    return counts
