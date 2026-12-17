"""Ultralytics YOLO-pose label files.

One line per person::

    <class> <cx> <cy> <w> <h> <x1> <y1> <v1> ... <x17> <y17> <v17>

All coordinates are normalised by image width/height. Visibility follows COCO: 0 = not labelled,
1 = labelled but occluded, 2 = labelled and visible. Unlabelled points are written as ``0 0 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from formguard.keypoints import NUM_KEYPOINTS

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PoseLabel:
    cls: int
    box: FloatArray  # (4,) cx, cy, w, h normalised
    keypoints: FloatArray  # (K, 3) x, y normalised + visibility (0/1/2)


def box_from_keypoints(
    xy: FloatArray, labelled: NDArray[np.bool_], width: int, height: int, pad: float = 0.1
) -> FloatArray | None:
    """Padded xyxy box around the labelled keypoints, clipped to the image (None if < 2 points)."""
    pts = xy[labelled & np.all(np.isfinite(xy), axis=1)]
    if len(pts) < 2:
        return None
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    margin = (hi - lo) * pad
    x1, y1 = np.maximum(lo - margin, 0.0)
    x2, y2 = np.minimum(hi + margin, [width - 1.0, height - 1.0])
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array([x1, y1, x2, y2])


def format_label(
    box_xyxy: FloatArray,
    xy: FloatArray,
    visibility: NDArray[np.integer],
    width: int,
    height: int,
    cls: int = 0,
) -> str:
    """One label line from a pixel xyxy box, ``(K, 2)`` pixel keypoints and COCO visibility."""
    x1, y1, x2, y2 = box_xyxy
    box = np.array(
        [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    )
    kp = np.zeros((len(xy), 3))
    for k, ((x, y), v) in enumerate(zip(xy, visibility, strict=True)):
        if v > 0 and np.isfinite(x) and np.isfinite(y):
            kp[k] = (x / width, y / height, float(v))
    return label_to_line(PoseLabel(cls=cls, box=box, keypoints=kp))


def parse_label_line(line: str, num_keypoints: int, dims: int = 3) -> PoseLabel:
    values = line.split()
    expected = 5 + num_keypoints * dims
    if len(values) != expected:
        raise ValueError(f"expected {expected} values, got {len(values)}: {line[:60]!r}")
    numbers = np.array([float(v) for v in values[1:]])
    kp = numbers[4:].reshape(num_keypoints, dims)
    if dims == 2:  # no visibility column: every point is labelled
        kp = np.concatenate([kp, np.full((num_keypoints, 1), 2.0)], axis=1)
    return PoseLabel(cls=int(float(values[0])), box=numbers[:4], keypoints=kp)


def read_labels(path: Path, num_keypoints: int = NUM_KEYPOINTS, dims: int = 3) -> list[PoseLabel]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    return [parse_label_line(ln, num_keypoints, dims) for ln in lines]


def write_labels(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def remap_label(label: PoseLabel, mapping: tuple[int, ...], cls: int = 0) -> PoseLabel:
    """Reorder a label's keypoints into COCO-17 using ``mapping`` (-1 = unlabelled)."""
    kp = np.zeros((len(mapping), 3))
    for dst, src in enumerate(mapping):
        if src >= 0:
            kp[dst] = label.keypoints[src]
    return PoseLabel(cls=cls, box=label.box, keypoints=kp)


def label_to_line(label: PoseLabel) -> str:
    values = [*label.box]
    for x, y, v in label.keypoints:
        values += [x, y, v] if v > 0 else [0.0, 0.0, 0.0]
    parts = [f"{v:.6f}" for v in values]
    for k in range(len(label.keypoints)):
        idx = 4 + 3 * k + 2
        parts[idx] = str(int(round(values[idx])))
    return f"{label.cls} " + " ".join(parts)
