"""Typed configuration loaded from YAML (``configs/formguard.yaml``).

The YAML file is the single source of truth for every threshold: the dataclasses here only
define structure and validation. Loading is strict: missing keys, unknown keys and values of
the wrong type raise :class:`ConfigError`, so a typo in the config never fails silently.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "formguard.yaml"

VIEW_NAMES = ("side", "front")
VIEW_MODES = ("auto", *VIEW_NAMES)
EXERCISE_NAMES = ("squat", "pushup")

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised when the configuration is missing keys, has unknown keys or invalid values."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_fraction(value: float, name: str) -> None:
    _require(0.0 <= value <= 1.0, f"{name} must be in [0, 1], got {value}")


def _check_positive(value: float, name: str) -> None:
    _require(value > 0, f"{name} must be > 0, got {value}")


def _check_views(views: tuple[str, ...], name: str) -> None:
    _require(len(views) > 0, f"{name} must list at least one view")
    bad = [v for v in views if v not in VIEW_NAMES]
    _require(not bad, f"{name}: unknown view(s) {bad}, expected {VIEW_NAMES}")


@dataclass(frozen=True)
class PoseConfig:
    model: str
    fallback_model: str
    imgsz: int
    device: str
    det_conf: float
    max_det: int
    kpt_conf: float
    keep_target_iou: float
    max_lost_frames: int

    def __post_init__(self) -> None:
        _require(self.imgsz > 0 and self.imgsz % 32 == 0, "pose.imgsz must be a multiple of 32")
        _check_fraction(self.det_conf, "pose.det_conf")
        _check_fraction(self.kpt_conf, "pose.kpt_conf")
        _check_fraction(self.keep_target_iou, "pose.keep_target_iou")
        _check_positive(self.max_det, "pose.max_det")


@dataclass(frozen=True)
class SmoothingConfig:
    ema_alpha: float
    max_missing_frames: int

    def __post_init__(self) -> None:
        _require(0.0 < self.ema_alpha <= 1.0, "smoothing.ema_alpha must be in (0, 1]")
        _require(self.max_missing_frames >= 0, "smoothing.max_missing_frames must be >= 0")


@dataclass(frozen=True)
class ViewConfig:
    mode: str
    side_max_ratio: float
    front_min_ratio: float
    window: int

    def __post_init__(self) -> None:
        _require(self.mode in VIEW_MODES, f"view.mode must be one of {VIEW_MODES}")
        _require(
            self.side_max_ratio < self.front_min_ratio,
            "view.side_max_ratio must be below view.front_min_ratio",
        )
        _check_positive(self.window, "view.window")


@dataclass(frozen=True)
class CalibrationConfig:
    """Calibration of the rest pose (standing for squats, top of the push-up for push-ups)."""

    frames: int
    min_signal: float
    max_signal_std: float
    baseline_update_alpha: float
    baseline_update_max_progress: float

    def __post_init__(self) -> None:
        _check_positive(self.frames, "calibration.frames")
        _check_fraction(self.baseline_update_alpha, "calibration.baseline_update_alpha")
        _check_fraction(
            self.baseline_update_max_progress, "calibration.baseline_update_max_progress"
        )


@dataclass(frozen=True)
class RepConfig:
    enter_descent: float
    top_return: float
    min_depth_progress: float
    bottom_hysteresis: float
    ascent_hysteresis: float
    min_duration_s: float
    max_duration_s: float
    max_missing_frames: int

    def __post_init__(self) -> None:
        _require(
            0 < self.top_return < self.enter_descent < self.min_depth_progress,
            "reps: need 0 < top_return < enter_descent < min_depth_progress",
        )
        _require(
            0 < self.bottom_hysteresis < self.ascent_hysteresis,
            "reps: need 0 < bottom_hysteresis < ascent_hysteresis",
        )
        _require(
            0 <= self.min_duration_s < self.max_duration_s,
            "reps: need 0 <= min_duration_s < max_duration_s",
        )


@dataclass(frozen=True)
class DepthRuleConfig:
    views: tuple[str, ...]
    max_hip_rel: float
    span: float

    def __post_init__(self) -> None:
        _check_views(self.views, "rules.depth.views")
        _check_positive(self.span, "rules.depth.span")


@dataclass(frozen=True)
class ForwardLeanRuleConfig:
    views: tuple[str, ...]
    max_trunk_deg: float
    max_trunk_minus_shin_deg: float
    min_progress: float
    span_deg: float
    min_duration_s: float

    def __post_init__(self) -> None:
        _check_views(self.views, "rules.forward_lean.views")
        _check_positive(self.span_deg, "rules.forward_lean.span_deg")


@dataclass(frozen=True)
class KneeValgusRuleConfig:
    views: tuple[str, ...]
    min_knee_ankle_ratio: float
    min_progress: float
    span: float
    min_duration_s: float

    def __post_init__(self) -> None:
        _check_views(self.views, "rules.knee_valgus.views")
        _check_positive(self.span, "rules.knee_valgus.span")


@dataclass(frozen=True)
class HeelLiftRuleConfig:
    views: tuple[str, ...]
    max_rise: float
    span: float
    min_duration_s: float

    def __post_init__(self) -> None:
        _check_views(self.views, "rules.heel_lift.views")
        _check_positive(self.span, "rules.heel_lift.span")


@dataclass(frozen=True)
class SquatRulesConfig:
    depth: DepthRuleConfig
    forward_lean: ForwardLeanRuleConfig
    knee_valgus: KneeValgusRuleConfig
    heel_lift: HeelLiftRuleConfig


@dataclass(frozen=True)
class Weights:
    """Maximum penalty (score points) per form error; subclass field names are label names."""

    def for_label(self, label: str) -> float:
        value = getattr(self, label, None)
        if not isinstance(value, float):
            raise KeyError(f"No scoring weight for label {label!r}")
        return value


@dataclass(frozen=True)
class SquatWeights(Weights):
    insufficient_depth: float
    excessive_forward_lean: float
    knee_valgus: float
    heel_lift: float


@dataclass(frozen=True)
class SquatConfig:
    calibration: CalibrationConfig
    reps: RepConfig
    rules: SquatRulesConfig
    weights: SquatWeights


@dataclass(frozen=True)
class PushupDepthRuleConfig:
    max_elbow_deg: float
    span_deg: float
    min_duration_s: float

    def __post_init__(self) -> None:
        _require(0 < self.max_elbow_deg < 180, "pushup.rules.depth.max_elbow_deg out of range")
        _check_positive(self.span_deg, "pushup.rules.depth.span_deg")


@dataclass(frozen=True)
class BodyLineRuleConfig:
    """Hip sag or pike: bend at the hip away from the straight shoulder-ankle line."""

    max_deg: float
    span_deg: float
    min_duration_s: float

    def __post_init__(self) -> None:
        _check_positive(self.max_deg, "pushup.rules hip max_deg")
        _check_positive(self.span_deg, "pushup.rules hip span_deg")


@dataclass(frozen=True)
class LockoutRuleConfig:
    min_elbow_deg: float
    span_deg: float
    top_window_s: float

    def __post_init__(self) -> None:
        _require(0 < self.min_elbow_deg <= 180, "pushup.rules.lockout.min_elbow_deg out of range")
        _check_positive(self.span_deg, "pushup.rules.lockout.span_deg")
        _check_positive(self.top_window_s, "pushup.rules.lockout.top_window_s")


@dataclass(frozen=True)
class PushupRulesConfig:
    depth: PushupDepthRuleConfig
    hip_sag: BodyLineRuleConfig
    hip_pike: BodyLineRuleConfig
    lockout: LockoutRuleConfig


@dataclass(frozen=True)
class PushupWeights(Weights):
    insufficient_depth: float
    hip_sag: float
    hip_pike: float
    incomplete_lockout: float


@dataclass(frozen=True)
class PushupConfig:
    min_trunk_lean_deg: float
    calibration: CalibrationConfig
    reps: RepConfig
    rules: PushupRulesConfig
    weights: PushupWeights

    def __post_init__(self) -> None:
        _require(0 < self.min_trunk_lean_deg < 90, "pushup.min_trunk_lean_deg must be in (0, 90)")


@dataclass(frozen=True)
class ScoringConfig:
    min_penalty_fraction: float

    def __post_init__(self) -> None:
        _check_fraction(self.min_penalty_fraction, "scoring.min_penalty_fraction")


@dataclass(frozen=True)
class CameraConfig:
    width: int
    height: int
    mirror: bool


@dataclass(frozen=True)
class UIConfig:
    feedback_seconds: float
    timeline_reps: int


@dataclass(frozen=True)
class FormGuardConfig:
    exercise: str  # default exercise of the live demo
    pose: PoseConfig
    smoothing: SmoothingConfig
    view: ViewConfig
    squat: SquatConfig
    pushup: PushupConfig
    scoring: ScoringConfig
    camera: CameraConfig
    ui: UIConfig

    def __post_init__(self) -> None:
        _require(self.exercise in EXERCISE_NAMES, f"exercise must be one of {EXERCISE_NAMES}")


def load_config(path: str | Path | None = None) -> FormGuardConfig:
    """Load and validate the YAML config (defaults to ``configs/formguard.yaml``)."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return build_config(FormGuardConfig, data)


def build_config(cls: type[T], data: Any, where: str = "") -> T:
    """Build dataclass ``cls`` from a nested mapping, strictly checking keys and types."""
    label = where or "config"
    _require(isinstance(data, Mapping), f"{label}: expected a mapping, got {type(data).__name__}")
    _require(is_dataclass(cls), f"{label}: {cls} is not a dataclass")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in fields(cls)]  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(names))
    missing = [n for n in names if n not in data]
    _require(not unknown, f"{label}: unknown key(s) {unknown}")
    _require(not missing, f"{label}: missing key(s) {missing}")
    kwargs = {
        name: _convert(data[name], hints[name], f"{where}.{name}" if where else name)
        for name in names
    }
    return cls(**kwargs)


def _convert(value: Any, tp: Any, where: str) -> Any:
    if isinstance(tp, type) and is_dataclass(tp):
        return build_config(tp, value, where)
    if typing.get_origin(tp) is dict:
        _require(isinstance(value, Mapping), f"{where}: expected a mapping")
        key_type, value_type = typing.get_args(tp)
        return {
            _convert(k, key_type, f"{where} key"): _convert(v, value_type, f"{where}.{k}")
            for k, v in value.items()
        }
    if typing.get_origin(tp) is tuple:
        _require(isinstance(value, list | tuple), f"{where}: expected a list")
        item_type = typing.get_args(tp)[0]
        return tuple(_convert(v, item_type, f"{where}[{i}]") for i, v in enumerate(value))
    if tp is bool:
        _require(isinstance(value, bool), f"{where}: expected true/false")
        return value
    if tp is int:
        _require(isinstance(value, int) and not isinstance(value, bool), f"{where}: expected int")
        return value
    if tp is float:
        _require(
            isinstance(value, int | float) and not isinstance(value, bool),
            f"{where}: expected a number",
        )
        return float(value)
    if tp is str:
        _require(isinstance(value, str), f"{where}: expected a string")
        return value
    raise ConfigError(f"{where}: unsupported field type {tp}")
