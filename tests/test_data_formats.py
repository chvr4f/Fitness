"""Common sample format, resampling, skeleton maps, YOLO label I/O and frame extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from formguard.data.frames import extract_frames, find_videos
from formguard.data.keypoint_maps import MEDIAPIPE33_TO_COCO17, PENN13_TO_COCO17, remap
from formguard.data.samples import Sample, load_samples, resample_sequence, save_samples
from formguard.data.yolo_pose import (
    box_from_keypoints,
    format_label,
    parse_label_line,
    read_labels,
    remap_label,
    write_labels,
)
from formguard.keypoints import FLIP_IDX

MEDIAPIPE_MIRROR = {0: 0, 2: 5, 5: 2, 7: 8, 8: 7}
MEDIAPIPE_MIRROR.update({a: a + 1 for a in (11, 13, 15, 23, 25, 27)})
MEDIAPIPE_MIRROR.update({a + 1: a for a in (11, 13, 15, 23, 25, 27)})
PENN_MIRROR = {a: a + 1 for a in (1, 3, 5, 7, 9, 11)} | {a + 1: a for a in (1, 3, 5, 7, 9, 11)}


def _sample(t: int = 64, label: str = "correct") -> Sample:
    return Sample(
        keypoints=np.zeros((t, 17, 2), np.float32),
        visibility=np.ones((t, 17), np.float32),
        label=label,
        dataset="test",
        subject_id="test:s1",
        view="side",
        source="a/b.csv",
        rep_index=1,
        fps=30.0,
        source_frames=90,
    )


def test_resample_interpolates_and_fills_dropouts() -> None:
    t = 11
    kp = np.zeros((t, 17, 2))
    kp[:, :, 0] = np.arange(t)[:, None]  # x = frame index for every joint
    vis = np.ones((t, 17))
    kp[5, 3] = np.nan  # one dropped frame for joint 3
    kp[:, 4] = np.nan  # joint 4 never seen
    out, out_vis = resample_sequence(kp, vis, 21)
    assert out.shape == (21, 17, 2)
    assert out[0, 0, 0] == pytest.approx(0.0) and out[-1, 0, 0] == pytest.approx(10.0)
    assert out[10, 3, 0] == pytest.approx(5.0)  # filled by interpolation
    assert np.isnan(out[:, 4]).all() and (out_vis[:, 4] == 0).all()


def test_samples_round_trip(tmp_path: Path) -> None:
    samples = [_sample(), _sample(label="insufficient_depth")]
    save_samples(tmp_path / "x.npz", samples)
    loaded = load_samples(tmp_path / "x.npz")
    assert [s.label for s in loaded] == ["correct", "insufficient_depth"]
    assert loaded[0].keypoints.shape == (64, 17, 2) and loaded[0].subject_id == "test:s1"


def test_sample_validation() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        _sample(label="bad_knees")
    with pytest.raises(ValueError):
        save_samples(Path("unused.npz"), [_sample(64), _sample(1)])  # mixed lengths


@pytest.mark.parametrize(
    ("mapping", "mirror"),
    [(MEDIAPIPE33_TO_COCO17, MEDIAPIPE_MIRROR), (PENN13_TO_COCO17, PENN_MIRROR)],
)
def test_skeleton_maps_respect_left_right(mapping: tuple[int, ...], mirror: dict[int, int]) -> None:
    """Mapping a joint's mirror partner must give the source joint's mirror partner."""
    for coco_idx, src in enumerate(mapping):
        partner = mapping[FLIP_IDX[coco_idx]]
        if src >= 0:
            assert mirror[src] == partner


def test_remap_marks_missing_joints() -> None:
    xy = np.arange(26, dtype=float).reshape(13, 2)
    kp, vis = remap(xy, np.ones(13), PENN13_TO_COCO17)
    assert np.isnan(kp[0]).all() and vis[0] == 0  # nose not in Penn
    assert kp[5].tolist() == xy[2].tolist() and vis[5] == 1  # left shoulder (Penn: right first)
    assert kp[6].tolist() == xy[1].tolist()  # right shoulder


def test_yolo_label_round_trip(tmp_path: Path) -> None:
    xy = np.array([[100.0 + 10 * k, 50.0 + 20 * k] for k in range(17)])
    vis = np.full(17, 2)
    vis[0] = 0
    vis[3] = 1
    box = box_from_keypoints(xy, vis > 0, 640, 480)
    assert box is not None and box[0] >= 0 and box[3] <= 479
    line = format_label(box, xy, vis, 640, 480)
    write_labels(tmp_path / "a.txt", [line, line])
    labels = read_labels(tmp_path / "a.txt")
    assert len(labels) == 2
    kp = labels[0].keypoints
    assert kp[0].tolist() == [0.0, 0.0, 0.0]
    assert kp[3, 2] == 1 and kp[5, 2] == 2
    assert kp[5, 0] == pytest.approx(150.0 / 640)


def test_remap_label_reorders_keypoints() -> None:
    values = ["0", "0.5", "0.5", "0.2", "0.4"] + ["0.1", "0.2", "2"] * 3
    label = parse_label_line(" ".join(values), num_keypoints=3)
    remapped = remap_label(label, (2, -1, 0) + (-1,) * 14)
    assert remapped.keypoints.shape == (17, 3)
    assert remapped.keypoints[0, 2] == 2 and remapped.keypoints[1, 2] == 0


def test_extract_frames(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for i in range(60):
        writer.write(np.full((240, 320, 3), i * 4, np.uint8))
    writer.release()
    assert find_videos([tmp_path]) == [video]
    frames = extract_frames(video, tmp_path / "out", every_s=0.5)
    assert len(frames) == 4  # 2 s of video, one frame every 0.5 s
    small = extract_frames(video, tmp_path / "small", every_s=0.5, max_frames=2, max_side=160)
    assert len(small) == 2
    assert cv2.imread(str(small[0])).shape[:2] == (120, 160)
