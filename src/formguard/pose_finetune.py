"""Settings and helpers for fine-tuning the pose model (``configs/pose_finetune.yaml``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from formguard.config import REPO_ROOT, ConfigError, build_config

if TYPE_CHECKING:
    import torch

DEFAULT_FINETUNE_CONFIG = REPO_ROOT / "configs" / "pose_finetune.yaml"


def repo_path(path: str | Path) -> Path:
    """Absolute path; relative paths are taken from the repository root."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


@dataclass(frozen=True)
class VariantConfig:
    data: str  # Ultralytics dataset YAML
    freeze: int  # number of leading layers kept frozen (0 = train everything)
    lr0: float
    epochs: int

    def __post_init__(self) -> None:
        if self.freeze < 0 or self.epochs < 1 or self.lr0 <= 0:
            raise ConfigError("variants: need freeze >= 0, epochs >= 1 and lr0 > 0")


@dataclass(frozen=True)
class MixConfig:
    """Average of the pretrained and a fine-tuned model's weights (``scripts/mix_pose.py``)."""

    variant: str  # the fine-tuned model to mix with the base model
    data: str  # dataset YAML whose val split chooses the share (dataset labels only)
    shares: tuple[float, ...]  # candidate shares of the fine-tuned weights
    max_pck_loss: float  # keep the smallest share that loses at most this much val PCK@0.1

    def __post_init__(self) -> None:
        if not self.shares or any(not 0 < s < 1 for s in self.shares) or self.max_pck_loss < 0:
            raise ConfigError("mix: need shares between 0 and 1 and max_pck_loss >= 0")


@dataclass(frozen=True)
class FinetuneConfig:
    base_model: str
    project: str
    imgsz: int
    batch: int
    device: str
    workers: int
    patience: int
    optimizer: str
    seed: int
    warmup_epochs: float
    warmup_bias_lr: float
    fliplr: float
    mosaic: float
    close_mosaic: int
    variants: dict[str, VariantConfig]
    mix: MixConfig

    def __post_init__(self) -> None:
        if not self.variants:
            raise ConfigError("pose_finetune: at least one variant is required")
        if self.mix.variant not in self.variants:
            raise ConfigError(f"mix.variant: unknown variant {self.mix.variant!r}")

    def weights_path(self, variant: str) -> Path:
        """Where the best weights of ``variant`` are kept for the demo and the evaluation."""
        return REPO_ROOT / "models" / f"formguard-pose-{variant}.pt"

    def train_args(self, variant: str, data_yaml: Path) -> dict[str, Any]:
        """Keyword arguments for ``YOLO.train`` for one variant."""
        v = self.variants[variant]
        return {
            "data": str(data_yaml),
            "epochs": v.epochs,
            "freeze": v.freeze or None,
            "lr0": v.lr0,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "device": self.device,
            "workers": self.workers,
            "patience": self.patience,
            "optimizer": self.optimizer,
            "seed": self.seed,
            "warmup_epochs": self.warmup_epochs,
            "warmup_bias_lr": self.warmup_bias_lr,
            "fliplr": self.fliplr,
            "mosaic": self.mosaic,
            "close_mosaic": self.close_mosaic,
            "project": str(repo_path(self.project)),
            "name": variant,
            "exist_ok": True,
            "pretrained": True,
            "plots": True,
        }


def load_finetune_config(path: str | Path | None = None) -> FinetuneConfig:
    config_path = Path(path) if path is not None else DEFAULT_FINETUNE_CONFIG
    with config_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return build_config(FinetuneConfig, data)


def mix_weights(
    base: Mapping[str, torch.Tensor], tuned: Mapping[str, torch.Tensor], share: float
) -> dict[str, torch.Tensor]:
    """``(1 - share) * base + share * tuned`` (integer counters are taken from ``tuned``)."""
    if base.keys() != tuned.keys():
        raise ValueError("the two models do not have the same layers")
    return {
        k: (1 - share) * base[k].float() + share * t.float() if t.is_floating_point() else t
        for k, t in tuned.items()
    }


def choose_share(val_pck: Mapping[float, float], tuned_pck: float, max_loss: float) -> float:
    """Smallest fine-tuned share within ``max_loss`` of the fine-tuned model's val PCK.

    Smallest, because the more pretrained weight is kept, the less general skill is forgotten.
    Falls back to 1.0 (the fine-tuned model) when every mix loses more.
    """
    good = [share for share, pck in val_pck.items() if pck >= tuned_pck - max_loss]
    return min(good, default=1.0)


def pick_device(device: str) -> str:
    """``auto`` -> ``0`` (first NVIDIA GPU), else ``mps`` (Apple GPU), else ``cpu``.

    Any other value (``0``, ``cuda:1``, ``mps``, ``cpu``) is returned unchanged.
    """
    if device != "auto":
        return device
    import torch  # heavy import, only when training

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolved_dataset_yaml(data_yaml: str | Path, out_dir: Path) -> Path:
    """Copy of an Ultralytics dataset YAML with an absolute ``path``.

    Ultralytics looks up relative dataset paths in its own global datasets folder, not next to
    the YAML, so the repo-relative path is made absolute in a copy under ``out_dir``.
    """
    src = repo_path(data_yaml)
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    if "path" not in data:
        raise ConfigError(f"{src}: dataset YAML has no 'path'")
    data["path"] = str(repo_path(data["path"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{src.stem}.resolved.yaml"
    dst.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return dst
