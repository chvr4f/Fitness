"""Tiny fake copies of each dataset's on-disk format, built from the synthetic squat model."""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
from synth import SquatSpec, default_conf, depth_profile, detection, pose_at

from formguard.data.keypoint_maps import MEDIAPIPE33_TO_COCO17, PENN13_TO_COCO17
from formguard.keypoints import KP
from formguard.pose import Detection

WIDTH, HEIGHT = 1280, 720


def squat_keypoints(spec: SquatSpec, reps: int = 1, lead_s: float = 1.0) -> np.ndarray:
    """``(T, 17, 2)`` pixel keypoints of a synthetic squat session at 30 fps."""
    return np.stack([pose_at(spec, s) for s in depth_profile(spec, reps, 30.0, lead_s)])


def mediapipe_csv(spec: SquatSpec, reps: int = 1) -> str:
    """A clip in the Zenodo 18859797 CSV format (MediaPipe 33 landmarks, normalised x/y)."""
    coco = squat_keypoints(spec, reps)
    header = ["Frame"] + [f"{c}_{i}" for i in range(33) for c in "xyzv"]
    rows = [",".join(header)]
    for f, kp in enumerate(coco, 1):
        lm = np.tile(kp.mean(axis=0), (33, 1))  # unmapped landmarks: somewhere on the body
        vis = np.full(33, 0.3)
        for coco_idx, mp_idx in enumerate(MEDIAPIPE33_TO_COCO17):
            lm[mp_idx] = kp[coco_idx]
            vis[mp_idx] = 0.99
        values = [str(f)]
        for (x, y), v in zip(lm, vis, strict=True):
            values += [f"{x / WIDTH:.6f}", f"{y / HEIGHT:.6f}", "0.0", f"{v:.4f}"]
        rows.append(",".join(values))
    return "\n".join(rows) + "\n"


def make_zenodo_raw(raw: Path) -> None:
    """Two extracted clips plus a zip that contains one new clip and one duplicate."""
    (raw / "00_Standard").mkdir(parents=True)
    (raw / "00_Standard" / "p01_Standard_01.csv").write_text(mediapipe_csv(SquatSpec()))
    (raw / "01_Err_Shallow").mkdir()
    (raw / "01_Err_Shallow" / "p02_Shallow_01.csv").write_text(
        mediapipe_csv(SquatSpec(thigh_deg=65.0))
    )
    with zipfile.ZipFile(raw / "02_Err_GoodMorning.zip", "w") as z:
        z.writestr(
            "02_Err_GoodMorning/p01_GM_01.csv",
            mediapipe_csv(SquatSpec(trunk_deg=70.0, shin_deg=15.0)),
        )
        z.writestr("00_Standard/p01_Standard_01.csv", mediapipe_csv(SquatSpec()))  # duplicate


def write_jpg(path: Path, width: int = 320, height: int = 240) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 127, np.uint8)
    cv2.imwrite(str(path), img)


class FakeEstimator:
    """Stands in for PoseEstimator: always 'detects' the synthetic athlete standing."""

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        return [detection(pose_at(SquatSpec(), 0.6), default_conf("side"))]


def make_penn_raw(raw: Path, n_frames: int = 12) -> None:
    """Penn Action layout: squat (train), squat (test), tennis (ignored), push-up (train)."""
    from scipy.io import savemat

    root = raw / "Penn_Action"
    coco = squat_keypoints(SquatSpec(), reps=1, lead_s=0.0)[:n_frames]
    penn = np.zeros((n_frames, 13, 2))
    penn[:, 0] = coco[:, 0]  # head ~ nose
    for coco_idx, penn_idx in enumerate(PENN13_TO_COCO17):
        if penn_idx >= 0:
            penn[:, penn_idx] = coco[:, coco_idx]
    visibility = np.ones((n_frames, 13), dtype=np.int32)
    visibility[:, PENN13_TO_COCO17[KP.R_ANKLE]] = 0  # right ankle annotated but occluded
    visibility[:, PENN13_TO_COCO17[KP.R_WRIST]] = 0  # right wrist invisible, no position:
    penn[:, PENN13_TO_COCO17[KP.R_WRIST]] = 0.75  # Penn stores a filler next to the corner
    bbox = np.tile([300.0, 200.0, 600.0, 700.0], (n_frames, 1))
    for vid, action, train in (
        ("0001", "squat", 1),
        ("0002", "squat", -1),
        ("0003", "tennis_serve", 1),
        ("0004", "pushup", 1),
    ):
        (root / "labels").mkdir(parents=True, exist_ok=True)
        savemat(
            root / "labels" / f"{vid}.mat",
            {
                "action": action,
                "pose": "side",
                "x": penn[..., 0],
                "y": penn[..., 1],
                "visibility": visibility,
                "bbox": bbox,
                "train": train,
                "nframes": n_frames,
                "dimensions": np.array([HEIGHT, WIDTH, n_frames]),
            },
        )
        for i in range(n_frames):
            write_jpg(root / "frames" / vid / f"{i + 1:06d}.jpg")
