"""Typed settings for dataset preparation (``configs/datasets.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from formguard.config import REPO_ROOT, ConfigError, build_config

DEFAULT_DATASETS_CONFIG = REPO_ROOT / "configs" / "datasets.yaml"

#: Labels a sample may carry. ``incorrect`` = bad form with an unknown error type (Mendeley).
SAMPLE_LABELS = (
    "correct",
    "insufficient_depth",
    "excessive_forward_lean",
    "heel_lift",
    "incorrect",
)


def _check_labels(labels: dict[str, str], where: str) -> None:
    bad = sorted(set(labels.values()) - set(SAMPLE_LABELS))
    if bad:
        raise ConfigError(f"{where}: unknown label(s) {bad}, expected {SAMPLE_LABELS}")


@dataclass(frozen=True)
class PathsConfig:
    raw: str
    keypoints: str
    sequences: str
    pose: str

    def resolve(self, name: str) -> Path:
        """Absolute path of one of the configured folders (relative paths = repo root)."""
        path = Path(getattr(self, name))
        return path if path.is_absolute() else REPO_ROOT / path


@dataclass(frozen=True)
class SequencesConfig:
    frames: int
    min_source_frames: int


@dataclass(frozen=True)
class SplitsConfig:
    seed: int
    val_fraction: float
    test_fraction: float
    folds: int

    def __post_init__(self) -> None:
        if not (0 <= self.val_fraction < 1 and 0 <= self.test_fraction < 1):
            raise ConfigError("splits: fractions must be in [0, 1)")
        if self.val_fraction + self.test_fraction >= 1:
            raise ConfigError("splits: val_fraction + test_fraction must be < 1")
        if self.folds < 2:
            raise ConfigError("splits.folds must be >= 2")


@dataclass(frozen=True)
class ZenodoSkeletonConfig:
    dir: str
    fps: float
    aspect_ratio: float
    min_visibility: float
    labels: dict[str, str]

    def __post_init__(self) -> None:
        _check_labels(self.labels, "zenodo_skeleton.labels")


@dataclass(frozen=True)
class MendeleyConfig:
    dir: str
    exercise_keyword: str
    video_extensions: tuple[str, ...]
    labels: dict[str, str]
    misfiled: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_labels(self.labels, "mendeley.labels")
        missing = {"good", "bad"} - set(self.labels)
        if missing:
            raise ConfigError(f"mendeley.labels must map {sorted(missing)}")


@dataclass(frozen=True)
class BinusConfig:
    dir: str
    labels: dict[str, str]

    def __post_init__(self) -> None:
        _check_labels(self.labels, "binus.labels")


@dataclass(frozen=True)
class PennActionConfig:
    dir: str
    actions: tuple[str, ...]
    frame_stride: int
    val_fraction: float

    def __post_init__(self) -> None:
        if not self.actions:
            raise ConfigError("penn_action.actions must list at least one action")
        if self.frame_stride < 1:
            raise ConfigError("penn_action.frame_stride must be >= 1")


@dataclass(frozen=True)
class RoboflowConfig:
    dir: str
    keypoint_map: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.keypoint_map and len(self.keypoint_map) != 17:
            raise ConfigError("roboflow.keypoint_map must be empty or list 17 indices")


@dataclass(frozen=True)
class PseudoLabelConfig:
    """Gaps in the pose labels filled with a pretrained model (see ``data/pseudo_labels.py``)."""

    enabled: bool
    model: str
    device: str
    imgsz: int
    keypoints: tuple[int, ...]  # COCO indices filled where the label has none
    min_kpt_conf: float
    match_iou: float
    min_person_conf: float
    max_overlap_iou: float

    def __post_init__(self) -> None:
        if any(not 0 <= k < 17 for k in self.keypoints):
            raise ConfigError("pseudo_labels.keypoints must be COCO indices 0-16")
        for name in ("min_kpt_conf", "match_iou", "min_person_conf", "max_overlap_iou"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ConfigError(f"pseudo_labels.{name} must be in [0, 1]")
        if self.max_overlap_iou >= self.match_iou:
            raise ConfigError("pseudo_labels.max_overlap_iou must be below match_iou")


@dataclass(frozen=True)
class PushupCutConfig:
    """How recorded push-ups are cut into reps (see ``data/pushup_segment.py``)."""

    min_drop: float
    top_band: float
    min_symmetry: float
    min_duration_s: float
    max_duration_s: float
    max_gap_s: float
    min_measured: float
    hand_window_s: float

    def __post_init__(self) -> None:
        if self.min_drop <= 0.0:
            raise ConfigError("labelling.cut.min_drop must be > 0")
        if not 0.0 <= self.top_band < 0.5:
            raise ConfigError("labelling.cut.top_band must be in [0, 0.5)")
        if not 0.0 < self.min_duration_s < self.max_duration_s:
            raise ConfigError("labelling.cut: need 0 < min_duration_s < max_duration_s")


@dataclass(frozen=True)
class LabellingConfig:
    """The manual push-up labels (see ``labelling.py``)."""

    dir: str
    model: str
    exercise_keyword: str
    view: str
    seed: int
    second_person_reps: int
    clip_max_width: int
    clip_margin: float
    clip_pad_s: float
    cut: PushupCutConfig

    @property
    def path(self) -> Path:
        return REPO_ROOT / self.dir


@dataclass(frozen=True)
class DatasetsConfig:
    paths: PathsConfig
    sequences: SequencesConfig
    splits: SplitsConfig
    zenodo_skeleton: ZenodoSkeletonConfig
    mendeley: MendeleyConfig
    labelling: LabellingConfig
    binus: BinusConfig
    penn_action: PennActionConfig
    roboflow: RoboflowConfig
    pseudo_labels: PseudoLabelConfig

    def raw_dir(self, dataset_dir: str) -> Path:
        return self.paths.resolve("raw") / dataset_dir


def load_datasets_config(path: str | Path | None = None) -> DatasetsConfig:
    config_path = Path(path) if path is not None else DEFAULT_DATASETS_CONFIG
    with config_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return build_config(DatasetsConfig, data)
