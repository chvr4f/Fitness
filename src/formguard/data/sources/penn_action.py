"""Penn Action: 2,326 sports videos with 13 annotated joints per frame (squat + push-up used).

Layout after extracting ``Penn_Action.tar.gz``::

    Penn_Action/frames/<video_id>/000001.jpg ...
    Penn_Action/labels/<video_id>.mat   (x, y, visibility, bbox, action, train, ...)

Frames of the configured actions become YOLO-pose images. Penn's own train/test split is kept
(validation videos are drawn from its training videos), so no video is in two splits. Face
points (absent in Penn) are left unlabelled. Joints marked invisible are of two kinds: some have
a real (occluded) position and get COCO visibility 1; most only have a placeholder next to the
image's top-left corner and are left unlabelled (see ``placeholder_joints``).
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formguard.data.config import PennActionConfig
from formguard.data.keypoint_maps import PENN13_TO_COCO17, remap
from formguard.data.sources import Report
from formguard.data.yolo_pose import ManifestRow, box_from_keypoints, format_label, write_labels

FloatArray = NDArray[np.float64]
DATASET = "penn_action"

#: Invisible joints without a position are stored as MATLAB's (1, 1), scaled with the frame: in
#: the squat and push-up videos always x == y <= 1.5 px, while every invisible joint with a real
#: position is more than 20 px from the corner. Any limit in between separates them.
PLACEHOLDER_MAX_PX = 5.0


@dataclass(frozen=True)
class PennVideo:
    video_id: str
    frames_dir: Path
    label: dict[str, Any]

    @property
    def is_train(self) -> bool:
        return int(self.label["train"]) == 1

    @property
    def action(self) -> str:
        return str(self.label.get("action", "")).strip().lower()


def load_penn_label(path: Path) -> dict[str, Any]:
    from scipy.io import loadmat  # imported lazily: only needed for Penn Action

    raw = loadmat(path, squeeze_me=True)
    return {k: v for k, v in raw.items() if not k.startswith("__")}


def discover(raw_dir: Path, cfg: PennActionConfig) -> tuple[list[PennVideo], Report]:
    report = Report(DATASET)
    label_files = sorted(p for p in raw_dir.rglob("*.mat") if p.parent.name == "labels")
    videos: list[PennVideo] = []
    for path in label_files:
        try:
            label = load_penn_label(path)
        except Exception as exc:  # noqa: BLE001 - a corrupt file should not stop the scan
            report.problem(f"{path.name}: unreadable ({exc})")
            continue
        if str(label.get("action", "")).strip().lower() not in cfg.actions:
            continue
        frames_dir = path.parent.parent / "frames" / path.stem
        if not frames_dir.is_dir():
            report.problem(f"{path.stem}: frames folder missing ({frames_dir})")
            continue
        videos.append(PennVideo(path.stem, frames_dir, label))
    report.found = len(videos)
    per_action = {a: sum(v.action == a for v in videos) for a in cfg.actions}
    report.notes.append(f"{len(label_files)} label files scanned, videos kept {per_action}")
    return videos, report


def placeholder_joints(xy: FloatArray, visible: FloatArray) -> NDArray[np.bool_]:
    """Invisible joints whose coordinates are a filler near (0, 0), not a position."""
    return (visible <= 0) & (np.max(xy, axis=-1) <= PLACEHOLDER_MAX_PX)


def coco_visibility(
    xy: FloatArray, visible: FloatArray, width: int, height: int
) -> NDArray[np.int64]:
    """COCO visibility: 2 visible, 1 annotated but occluded, 0 unlabelled or outside the image."""
    inside = (
        np.all(np.isfinite(xy), axis=1)
        & (xy[:, 0] >= 0)
        & (xy[:, 1] >= 0)
        & (xy[:, 0] < width)
        & (xy[:, 1] < height)
    )
    return np.where(inside, np.where(visible > 0, 2, 1), 0).astype(np.int64)


def _frame_annotation(
    label: dict[str, Any], i: int
) -> tuple[FloatArray, FloatArray, FloatArray | None, int, int]:
    height, width = int(label["dimensions"][0]), int(label["dimensions"][1])
    xy13 = np.stack([np.atleast_2d(label["x"])[i], np.atleast_2d(label["y"])[i]], axis=1)
    vis13 = np.atleast_2d(label["visibility"])[i].astype(np.float64)
    xy13 = np.where(placeholder_joints(xy13, vis13)[:, None], np.nan, xy13.astype(np.float64))
    xy17, visible17 = remap(xy13, vis13, PENN13_TO_COCO17)  # face points: NaN (unlabelled)
    bboxes = np.atleast_2d(label.get("bbox", np.zeros((0, 4))))
    box = bboxes[i].astype(np.float64) if i < len(bboxes) else None
    return xy17, visible17, box, width, height


def convert_to_yolo(
    videos: list[PennVideo],
    out_root: Path,
    cfg: PennActionConfig,
    seed: int,
    report: Report,
    manifest: list[ManifestRow] | None = None,
) -> dict[str, int]:
    """Write sampled frames to ``out_root/{images,labels}/{train,val,test}``.

    Each written image is also appended to ``manifest`` (if given).
    """
    train_ids = sorted(v.video_id for v in videos if v.is_train)
    rng = random.Random(seed)
    rng.shuffle(train_ids)
    val_ids = set(train_ids[: round(len(train_ids) * cfg.val_fraction)])
    counts = {"train": 0, "val": 0, "test": 0}
    for video in videos:
        split = "test" if not video.is_train else "val" if video.video_id in val_ids else "train"
        n_frames = int(np.atleast_2d(video.label["x"]).shape[0])
        for i in range(0, n_frames, cfg.frame_stride):
            image = video.frames_dir / f"{i + 1:06d}.jpg"
            if not image.exists():
                report.problem(f"{video.video_id}: missing frame {image.name}")
                continue
            xy, visible, box, width, height = _frame_annotation(video.label, i)
            vis = coco_visibility(xy, visible, width, height)
            if box is None or not (box[2] > box[0] and box[3] > box[1]):
                box = box_from_keypoints(xy, vis > 0, width, height)
            if box is None or (vis > 0).sum() < 4:
                continue  # too little of the person annotated to be useful
            name = f"penn_{video.video_id}_{i + 1:06d}"
            dst = out_root / "images" / split / f"{name}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dst)
            write_labels(
                out_root / "labels" / split / f"{name}.txt",
                [format_label(box, xy, vis, width, height)],
            )
            counts[split] += 1
            if manifest is not None:
                image_rel = f"images/{split}/{name}.jpg"
                manifest.append(
                    ManifestRow(image_rel, split, DATASET, video.action, video.video_id)
                )
    report.used = sum(counts.values())
    return counts
