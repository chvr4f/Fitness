"""The common sample format shared by every dataset converter.

A *sample* is one rep (or, for image datasets, one frame) of COCO-17 keypoints:

* ``keypoints``: ``(T, 17, 2)`` float32, in **image-height units** (pixels / image height), so x
  and y share one unit and angles are undistorted. NaN = missing.
* ``visibility``: ``(T, 17)`` float32 in [0, 1] (detector confidence); 0 = missing.
* metadata: label, dataset, subject id, view, source file, rep index, fps, original length and an
  optional predefined split (``train``/``test`` when the dataset ships its own split).

Rep datasets use ``T = 64`` (resampled); frame datasets (Binus) use ``T = 1``. A whole dataset is
stored as one compressed ``.npz`` with stacked arrays, loadable without pickle.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from formguard.data.config import SAMPLE_LABELS
from formguard.keypoints import NUM_KEYPOINTS

FloatArray = NDArray[np.float64]
F32Array = NDArray[np.float32]

VIEWS = ("side", "front", "diagonal", "unknown")


@dataclass(frozen=True)
class Sample:
    keypoints: F32Array  # (T, 17, 2)
    visibility: F32Array  # (T, 17)
    label: str
    dataset: str
    subject_id: str  # "" when unknown; otherwise prefixed with the dataset, e.g. "zenodo:p01"
    view: str
    source: str  # path of the source file relative to the dataset's raw folder
    rep_index: int  # 1-based rep number within the source (0 for single frames)
    fps: float
    source_frames: int  # number of frames before resampling
    split: str = ""  # predefined split from the dataset ("" = none)

    def __post_init__(self) -> None:
        if self.keypoints.ndim != 3 or self.keypoints.shape[1:] != (NUM_KEYPOINTS, 2):
            raise ValueError(f"keypoints must be (T, 17, 2), got {self.keypoints.shape}")
        if self.visibility.shape != self.keypoints.shape[:2]:
            raise ValueError("visibility must be (T, 17) matching keypoints")
        if self.label not in SAMPLE_LABELS:
            raise ValueError(f"unknown label {self.label!r}")
        if self.view not in VIEWS:
            raise ValueError(f"unknown view {self.view!r}")


_STRING_FIELDS = ("label", "dataset", "subject_id", "view", "source", "split")


def save_samples(path: Path, samples: Sequence[Sample]) -> None:
    """Stack samples (all with the same T) into one compressed npz."""
    if not samples:
        raise ValueError("no samples to save")
    lengths = {s.keypoints.shape[0] for s in samples}
    if len(lengths) != 1:
        raise ValueError(f"all samples must have the same length, got {sorted(lengths)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "keypoints": np.stack([s.keypoints for s in samples]).astype(np.float32),
        "visibility": np.stack([s.visibility for s in samples]).astype(np.float32),
        "rep_index": np.array([s.rep_index for s in samples], dtype=np.int32),
        "fps": np.array([s.fps for s in samples], dtype=np.float32),
        "source_frames": np.array([s.source_frames for s in samples], dtype=np.int32),
    }
    for name in _STRING_FIELDS:
        arrays[name] = np.array([getattr(s, name) for s in samples], dtype=str)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]


def load_samples(path: Path) -> list[Sample]:
    with np.load(path, allow_pickle=False) as data:
        n = data["keypoints"].shape[0]
        return [
            Sample(
                keypoints=data["keypoints"][i],
                visibility=data["visibility"][i],
                label=str(data["label"][i]),
                dataset=str(data["dataset"][i]),
                subject_id=str(data["subject_id"][i]),
                view=str(data["view"][i]),
                source=str(data["source"][i]),
                rep_index=int(data["rep_index"][i]),
                fps=float(data["fps"][i]),
                source_frames=int(data["source_frames"][i]),
                split=str(data["split"][i]),
            )
            for i in range(n)
        ]


def resample_sequence(
    keypoints: FloatArray, visibility: FloatArray, frames: int
) -> tuple[F32Array, F32Array]:
    """Linearly resample a ``(T, 17, 2)`` sequence (and ``(T, 17)`` visibility) to ``frames``.

    Each joint is interpolated over the frames where it is present, so short dropouts are
    filled. Joints present in fewer than 2 frames become NaN with visibility 0.
    """
    kp = np.asarray(keypoints, dtype=np.float64)
    vis = np.asarray(visibility, dtype=np.float64)
    t_src = np.linspace(0.0, 1.0, kp.shape[0]) if kp.shape[0] > 1 else np.zeros(1)
    t_dst = np.linspace(0.0, 1.0, frames)
    out_kp = np.full((frames, NUM_KEYPOINTS, 2), np.nan)
    out_vis = np.zeros((frames, NUM_KEYPOINTS))
    for j in range(NUM_KEYPOINTS):
        ok = np.all(np.isfinite(kp[:, j]), axis=1) & (vis[:, j] > 0)
        if ok.sum() < 2:
            continue
        for c in range(2):
            out_kp[:, j, c] = np.interp(t_dst, t_src[ok], kp[ok, j, c])
        out_vis[:, j] = np.interp(t_dst, t_src, np.where(ok, vis[:, j], 0.0))
    return out_kp.astype(np.float32), out_vis.astype(np.float32)
