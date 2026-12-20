"""The trained push-up form classifiers: a 1D-CNN, a GRU and a logistic regression baseline.

All three answer the same question for each fault separately ("is it in this rep?"), so a rep can
have several faults or none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import Tensor, nn

from formguard.config import REPO_ROOT, ConfigError, build_config
from formguard.form_features import CHANNELS

FloatArray = NDArray[np.float64]

DEFAULT_FORM_CONFIG = REPO_ROOT / "configs" / "form_classifier.yaml"
NETWORKS = ("cnn", "gru")


@dataclass(frozen=True)
class TrainingConfig:
    steps: int
    batch: int
    learning_rate: float
    weight_decay: float
    hidden: int
    dropout: float
    max_pos_weight: float
    noise: float
    max_trim: float
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_trim < 0.5:
            raise ConfigError("training.max_trim must be in [0, 0.5)")
        if not self.seeds:
            raise ConfigError("training.seeds must list at least one seed")


@dataclass(frozen=True)
class EvaluationConfig:
    inner_folds: int
    bootstrap: int
    seed: int


@dataclass(frozen=True)
class FormClassifierConfig:
    labels: str
    faults: tuple[str, ...]
    frames: int
    report_dir: str
    previous_rules: dict[str, float]
    training: TrainingConfig
    evaluation: EvaluationConfig

    def __post_init__(self) -> None:
        if set(self.previous_rules) != set(self.faults):
            raise ConfigError("previous_rules must give one limit for each of the faults")


def load_form_config(path: Path = DEFAULT_FORM_CONFIG) -> FormClassifierConfig:
    with path.open(encoding="utf-8") as fh:
        return build_config(FormClassifierConfig, yaml.safe_load(fh))


class FormCNN(nn.Module):
    """Two convolutions over time, then the average over the rep."""

    def __init__(self, channels: int, outputs: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, hidden, 5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, outputs))

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.head(self.body(x.transpose(1, 2)).mean(dim=2))
        return out


class FormGRU(nn.Module):
    """A GRU that reads the rep in both directions, then the average over the rep."""

    def __init__(self, channels: int, outputs: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, outputs))

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.head(self.gru(x)[0].mean(dim=1))
        return out


def make_network(kind: str, outputs: int, cfg: TrainingConfig) -> nn.Module:
    classes = {"cnn": FormCNN, "gru": FormGRU}
    return classes[kind](len(CHANNELS), outputs, cfg.hidden, cfg.dropout)


@dataclass(frozen=True)
class Scaler:
    """Standardises inputs with the training reps' statistics; unseen values become average."""

    mean: FloatArray
    std: FloatArray

    @classmethod
    def fit(cls, x: FloatArray) -> Scaler:
        flat = x.reshape(-1, x.shape[-1])
        return cls(np.nanmean(flat, axis=0), np.nanstd(flat, axis=0) + 1e-6)

    def apply(self, x: FloatArray) -> FloatArray:
        return np.clip(np.nan_to_num((x - self.mean) / self.std, nan=0.0), -5.0, 5.0)


def _pos_weight(y: FloatArray, limit: float) -> Tensor:
    positives = y.sum(axis=0)
    return torch.tensor(
        np.clip((len(y) - positives) / np.maximum(positives, 1.0), 1.0, limit), dtype=torch.float32
    )


def _random_trim(x: Tensor, max_trim: float, rng: torch.Generator) -> Tensor:
    """Cut a random share off both ends of every rep and stretch the rest back to full length."""
    n, frames, channels = x.shape
    start = torch.rand(n, 1, generator=rng) * max_trim
    end = 1.0 - torch.rand(n, 1, generator=rng) * max_trim
    position = (start + (end - start) * torch.linspace(0.0, 1.0, frames)) * (frames - 1)
    low = position.floor().long().clamp(0, frames - 2)
    part = (position - low).unsqueeze(2)
    index = low.unsqueeze(2).expand(-1, -1, channels)
    return x.gather(1, index) * (1.0 - part) + x.gather(1, index + 1) * part


def train_network(
    kind: str, x: FloatArray, y: FloatArray, cfg: TrainingConfig, seed: int
) -> nn.Module:
    """Train one network on scaled ``(N, T, C)`` inputs and ``(N, faults)`` 0/1 targets."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    inputs = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    net = make_network(kind, y.shape[1], cfg)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(y, cfg.max_pos_weight))
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.learning_rate, total_steps=cfg.steps
    )
    for _ in range(cfg.steps):
        pick = torch.randint(0, len(inputs), (cfg.batch,), generator=rng)
        batch = _random_trim(inputs[pick], cfg.max_trim, rng)
        batch = batch + cfg.noise * torch.randn(batch.shape, generator=rng)
        loss = loss_fn(net(batch), targets[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.eval()


def predict_network(nets: Sequence[nn.Module], x: FloatArray) -> FloatArray:
    """``(N, faults)`` probabilities, averaged over the networks."""
    inputs = torch.tensor(x, dtype=torch.float32)
    with torch.no_grad():
        return np.mean([torch.sigmoid(net(inputs)).numpy() for net in nets], axis=0).astype(
            np.float64
        )


def fit_logistic(x: FloatArray, y: FloatArray, cfg: TrainingConfig, l2: float = 0.01) -> FloatArray:
    """Logistic regression weights ``(features + 1, faults)`` on scaled ``(N, F)`` inputs."""
    design = torch.tensor(np.column_stack([x, np.ones(len(x))]))
    targets = torch.tensor(y)
    weights = torch.zeros((design.shape[1], y.shape[1]), dtype=torch.float64, requires_grad=True)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(y, cfg.max_pos_weight).double())
    optimizer = torch.optim.LBFGS([weights], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss: Tensor = loss_fn(design @ weights, targets) + l2 * (weights[:-1] ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach().numpy().astype(np.float64)


def predict_logistic(weights: FloatArray, x: FloatArray) -> FloatArray:
    logits = np.column_stack([x, np.ones(len(x))]) @ weights
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def best_threshold(scores: FloatArray, truth: NDArray[np.bool_]) -> float:
    """Threshold with the highest F1 (``score >= threshold`` means "fault").

    Equally good thresholds: the highest wins, so that fewer reps are criticised. Infinity (never
    report it) if the fault does not occur.
    """
    known = np.isfinite(scores)
    s, t = scores[known], truth[known]
    if not t.any():
        return float("inf")
    values = np.unique(s)
    candidates = np.concatenate([[values[0]], (values[1:] + values[:-1]) / 2])
    hits = np.array([np.sum(t & (s >= c)) for c in candidates], dtype=np.float64)
    flagged = np.array([np.sum(s >= c) for c in candidates], dtype=np.float64)
    f1 = 2 * hits / (flagged + t.sum())
    return float(candidates[np.flatnonzero(f1 >= f1.max() - 1e-12)[-1]])
