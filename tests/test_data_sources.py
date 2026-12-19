"""End-to-end converter tests on fake copies of each dataset's real file layout."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml
from datafakes import (
    HEIGHT,
    WIDTH,
    FakeEstimator,
    make_penn_raw,
    make_zenodo_raw,
    squat_keypoints,
    write_jpg,
)
from synth import SquatSpec, default_conf

from formguard.config import FormGuardConfig
from formguard.data.config import DatasetsConfig, PathsConfig, load_datasets_config
from formguard.data.sources import binus, mendeley, penn_action, roboflow, zenodo_skeleton
from formguard.data.video_keypoints import VideoKeypoints
from formguard.data.yolo_pose import ManifestRow, read_labels, read_manifest, write_manifest
from formguard.features import inclination_deg
from formguard.keypoints import FLIP_IDX, KP


@pytest.fixture
def ds(tmp_path: Path) -> DatasetsConfig:
    cfg = load_datasets_config()
    paths = PathsConfig(
        raw=str(tmp_path / "raw"),
        keypoints=str(tmp_path / "keypoints"),
        sequences=str(tmp_path / "sequences"),
        pose=str(tmp_path / "pose"),
    )
    return dataclasses.replace(cfg, paths=paths)


# --------------------------------------------------------------------------- Zenodo skeleton


def test_zenodo_discover_reads_folders_and_zips(ds: DatasetsConfig) -> None:
    raw = ds.raw_dir(ds.zenodo_skeleton.dir)
    make_zenodo_raw(raw)
    clips, report = zenodo_skeleton.discover(raw, ds.zenodo_skeleton)
    assert sorted(c.class_token for c in clips) == ["gm", "shallow", "standard"]
    assert report.found == 3 and "duplicate" in report.notes[0]


def test_zenodo_convert(ds: DatasetsConfig, cfg: FormGuardConfig) -> None:
    raw = ds.raw_dir(ds.zenodo_skeleton.dir)
    make_zenodo_raw(raw)
    clips, report = zenodo_skeleton.discover(raw, ds.zenodo_skeleton)
    samples = {s.label: s for s in zenodo_skeleton.convert(clips, ds, cfg, report)}
    assert set(samples) == {"correct", "insufficient_depth", "excessive_forward_lean"}
    good = samples["correct"]
    assert good.keypoints.shape == (64, 17, 2)
    assert good.subject_id == "zenodo:p01" and good.view == "side"
    assert good.source_frames < 100  # rep was cut out of the clip (standing lead-in dropped)
    # With the right aspect ratio, angles survive the normalise -> rescale round trip.
    gm = samples["excessive_forward_lean"]
    trunk = [inclination_deg(f[KP.L_HIP], f[KP.L_SHOULDER]) for f in gm.keypoints.astype(float)]
    assert max(trunk) == pytest.approx(70.0, abs=2.0)


# --------------------------------------------------------------------------- Mendeley


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("Squat/S01_squat_good_front.mp4", ("s01", "good", "front")),
        ("Subject 12/Bad/Side/squat.MP4", ("s12", "bad", "side")),
        (
            "Dataset Exercise-wise/Bodyweight Squat/sub03_Bad_Diagonal.mp4",
            ("s03", "bad", "diagonal"),
        ),
        ("quality-wise/good/P7-squat-lateral.mov", ("s07", "good", "side")),
    ],
)
def test_mendeley_path_parsing(path: str, expected: tuple[str, str, str]) -> None:
    assert mendeley.parse_video_path(path) == expected


def test_mendeley_path_parsing_reports_what_is_missing() -> None:
    with pytest.raises(ValueError, match="view not found, subject not found"):
        mendeley.parse_video_path("squat_good.mp4")


def _touch_video(path: Path, size: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)


def test_mendeley_discover_filters_and_dedupes(ds: DatasetsConfig) -> None:
    raw = ds.raw_dir(ds.mendeley.dir)
    _touch_video(raw / "exercise-wise" / "S01_squat_good_side.mp4")
    _touch_video(raw / "quality-wise" / "S01_squat_good_side.mp4")  # same video, other layout
    _touch_video(raw / "exercise-wise" / "S01_pushup_good_side.mp4")  # not a squat
    _touch_video(raw / "exercise-wise" / "squat_mystery.mp4")  # unparseable
    videos, report = mendeley.discover(raw, ds.mendeley)
    assert [v.subject for v in videos] == ["s01"]
    assert len(report.problems) == 1 and "duplicate" in report.notes[0]


def test_mendeley_convert_uses_cached_keypoints(ds: DatasetsConfig, cfg: FormGuardConfig) -> None:
    raw = ds.raw_dir(ds.mendeley.dir)
    _touch_video(raw / "S02_squat_bad_side.mp4")
    videos, report = mendeley.discover(raw, ds.mendeley)
    kp = squat_keypoints(SquatSpec(thigh_deg=65.0), reps=3)
    conf = np.tile(default_conf("side"), (len(kp), 1))
    cache = ds.paths.resolve("keypoints") / "mendeley" / "testmodel" / "S02_squat_bad_side.mp4.npz"
    VideoKeypoints(kp, conf, np.arange(len(kp)) / 30.0, WIDTH, HEIGHT, 30.0).save(cache)

    def no_model() -> FakeEstimator:
        raise AssertionError("cached keypoints must be used")

    samples = mendeley.convert(videos, ds, cfg, no_model, "testmodel", report)  # type: ignore[arg-type]
    assert len(samples) == 3
    assert {s.label for s in samples} == {"incorrect"}
    assert [s.rep_index for s in samples] == [1, 2, 3]
    assert samples[0].subject_id == "mendeley:s02" and samples[0].view == "side"
    assert np.nanmax(samples[0].keypoints[..., 1]) < 1.0  # image-height units


# --------------------------------------------------------------------------- Binus


def test_binus_discover_and_convert(ds: DatasetsConfig, cfg: FormGuardConfig) -> None:
    raw = ds.raw_dir(ds.binus.dir) / "Dataset"
    write_jpg(raw / "train" / "Bad back" / "Bad Back (1).jpg")
    write_jpg(raw / "test" / "Bad Heel" / "Bad Heel (1).jpg")
    write_jpg(raw / "test" / "Good" / "Good (1).jpg")
    write_jpg(raw / "train" / "Bad knees" / "x.jpg")  # not a known class
    images, report = binus.discover(ds.raw_dir(ds.binus.dir), ds.binus)
    assert sorted((i.split, i.label) for i in images) == [
        ("test", "correct"),
        ("test", "heel_lift"),
        ("train", "excessive_forward_lean"),
    ]
    assert len(report.problems) == 1
    fake = FakeEstimator()
    samples = binus.convert(images, cfg, lambda: fake, report)  # type: ignore[arg-type,return-value]
    assert len(samples) == 3 and fake.calls == 3
    assert samples[0].keypoints.shape == (1, 17, 2) and samples[0].view == "side"


# --------------------------------------------------------------------------- Penn Action


def test_penn_action_to_yolo(ds: DatasetsConfig) -> None:
    raw = ds.raw_dir(ds.penn_action.dir)
    make_penn_raw(raw, n_frames=12)
    videos, report = penn_action.discover(raw, ds.penn_action)
    assert sorted(v.video_id for v in videos) == ["0001", "0002", "0004"]  # tennis skipped
    out = ds.paths.resolve("pose")
    cfg = dataclasses.replace(ds.penn_action, val_fraction=0.0)
    manifest: list[ManifestRow] = []
    counts = penn_action.convert_to_yolo(videos, out, cfg, 0, report, manifest)
    assert counts == {"train": 8, "val": 0, "test": 4}  # 12 frames, every 3rd
    assert len(manifest) == 12
    assert {(r.group, r.split) for r in manifest} == {
        ("squat", "train"),
        ("squat", "test"),
        ("pushup", "train"),
    }
    assert all((out / r.image).exists() for r in manifest)
    write_manifest(out / "manifest.csv", manifest)
    assert read_manifest(out / "manifest.csv") == manifest
    (label,) = read_labels(next((out / "labels" / "train").glob("*.txt")))
    assert label.keypoints[KP.NOSE].tolist() == [0.0, 0.0, 0.0]  # no face points in Penn
    assert label.keypoints[KP.R_ANKLE, 2] == 1  # annotated but occluded
    assert label.keypoints[KP.R_WRIST].tolist() == [0.0, 0.0, 0.0]  # placeholder, not a position
    assert label.keypoints[KP.L_KNEE, 2] == 2
    assert (out / "images" / "train" / "penn_0001_000001.jpg").exists()


# --------------------------------------------------------------------------- Roboflow


def _roboflow_export(root: Path, num_kpt: int = 17, flip: list[int] | None = None) -> None:
    meta = {"kpt_shape": [num_kpt, 3], "names": ["squat", "pushup"], "nc": 2}
    if flip is not None:
        meta["flip_idx"] = flip
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(yaml.safe_dump(meta))
    for split in ("train", "valid", "test"):
        write_jpg(root / split / "images" / f"{split}_1.jpg")
        kps = " ".join(f"{0.1 + 0.01 * k:.3f} 0.5 2" for k in range(num_kpt))
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "labels" / f"{split}_1.txt").write_text(f"1 0.5 0.5 0.4 0.8 {kps}\n")


def test_roboflow_coco_export_is_copied(ds: DatasetsConfig) -> None:
    raw = ds.raw_dir(ds.roboflow.dir)
    _roboflow_export(raw, flip=list(FLIP_IDX))
    export, report = roboflow.discover(raw, ds.roboflow)
    assert export is not None and set(export.splits) == {"train", "val", "test"}
    out = ds.paths.resolve("pose")
    assert roboflow.convert_to_yolo(export, out, report) == {"train": 1, "val": 1, "test": 1}
    (label,) = read_labels(out / "labels" / "val" / "rf_valid_1.txt")
    assert label.cls == 0  # every class becomes "person"


def test_roboflow_non_coco_layout_needs_a_map(ds: DatasetsConfig) -> None:
    raw = ds.raw_dir(ds.roboflow.dir)
    _roboflow_export(raw, num_kpt=5)
    export, report = roboflow.discover(raw, ds.roboflow)
    assert export is None and "keypoint_map" in report.problems[0]

    mapped = dataclasses.replace(ds.roboflow, keypoint_map=(0, 1, 2, 3, 4) + (-1,) * 12)
    export, report = roboflow.discover(raw, mapped)
    assert export is not None
    roboflow.convert_to_yolo(export, ds.paths.resolve("pose"), report)
    (label,) = read_labels(ds.paths.resolve("pose") / "labels" / "train" / "rf_train_1.txt")
    assert label.keypoints[4, 2] == 2 and label.keypoints[5, 2] == 0


def test_roboflow_wrong_flip_order_is_rejected(ds: DatasetsConfig) -> None:
    raw = ds.raw_dir(ds.roboflow.dir)
    _roboflow_export(raw, flip=list(range(17)))
    export, report = roboflow.discover(raw, ds.roboflow)
    assert export is None and "flip_idx" in report.problems[0]
