"""Rep and session form scores (0-100).

A rep starts at 100. Each failed check costs between ``min_penalty_fraction * weight`` (just
past the threshold) and ``weight`` (one full "span" or more past it), so the score reflects
how bad an error was, not only whether it happened. Weights are set per exercise in the config.
"""

from __future__ import annotations

from collections.abc import Sequence

from formguard.config import ScoringConfig, Weights
from formguard.rules import CheckResult, RepAssessment


def check_penalty(check: CheckResult, weights: Weights, cfg: ScoringConfig) -> float:
    if not check.failed:
        return 0.0
    weight = weights.for_label(check.label.value)
    base = cfg.min_penalty_fraction
    fraction = min(1.0, base + (1.0 - base) * max(0.0, check.excess))
    return weight * fraction


def rep_score(assessment: RepAssessment, weights: Weights, cfg: ScoringConfig) -> float:
    penalty = sum(check_penalty(c, weights, cfg) for c in assessment.checks)
    return max(0.0, 100.0 - penalty)


def session_score(rep_scores: Sequence[float]) -> float | None:
    """Mean rep score, or ``None`` before the first rep."""
    if not rep_scores:
        return None
    return sum(rep_scores) / len(rep_scores)
