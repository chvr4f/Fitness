"""Settings and page texts of the web app, from ``configs/web_app.yaml`` (strict, like the rest)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from formguard.config import EXERCISE_NAMES, REPO_ROOT, ConfigError, FormGuardConfig, build_config
from formguard.exercises import make_exercise
from formguard.rules import FormLabel

DEFAULT_WEB_CONFIG_PATH = REPO_ROOT / "configs" / "web_app.yaml"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class FramesConfig:
    jpeg_quality: float
    in_flight: int
    max_bytes: int

    def __post_init__(self) -> None:
        _require(0 < self.jpeg_quality <= 1, "frames.jpeg_quality must be in (0, 1]")
        _require(1 <= self.in_flight <= 4, "frames.in_flight must be in [1, 4]")
        _require(self.max_bytes >= 10_000, "frames.max_bytes must be >= 10000")


@dataclass(frozen=True)
class CheckText:
    label: str
    help: str  # what to do when the check is not met


@dataclass(frozen=True)
class SetupChecksText:
    body: CheckText
    view: CheckText
    still: CheckText


@dataclass(frozen=True)
class Tip:
    title: str
    text: str


@dataclass(frozen=True)
class ExerciseText:
    title: str
    unit: str  # one repetition, singular
    camera: str
    checks: SetupChecksText
    tips: dict[str, Tip]  # by form label


@dataclass(frozen=True)
class WebConfig:
    port: int
    frames: FramesConfig
    goals: tuple[int, ...]
    finish_delay_s: float
    exercises: dict[str, ExerciseText]

    def __post_init__(self) -> None:
        _require(1024 <= self.port <= 65535, "port must be in [1024, 65535]")
        _require(
            all(g > 0 for g in self.goals) and list(self.goals) == sorted(set(self.goals)),
            "goals must be increasing positive numbers",
        )
        _require(self.finish_delay_s >= 0, "finish_delay_s must be >= 0")
        _require(
            set(self.exercises) == set(EXERCISE_NAMES),
            f"exercises must be exactly {EXERCISE_NAMES}, got {tuple(self.exercises)}",
        )


def load_web_config(formguard: FormGuardConfig, path: Path | None = None) -> WebConfig:
    """Load the settings and check that every form label of every exercise has a tip."""
    with (path or DEFAULT_WEB_CONFIG_PATH).open(encoding="utf-8") as fh:
        cfg = build_config(WebConfig, yaml.safe_load(fh))
    for name, text in cfg.exercises.items():
        labels = {x.value for x in make_exercise(name, formguard).feedback}
        labels.discard(FormLabel.CORRECT.value)
        missing, unknown = sorted(labels - set(text.tips)), sorted(set(text.tips) - labels)
        _require(
            not missing and not unknown,
            f"exercises.{name}.tips: missing {missing}, unknown {unknown}",
        )
    return cfg
