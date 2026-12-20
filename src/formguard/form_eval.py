"""Are the trained form classifiers better than the rules, on people they have never seen?

Leave-one-person-out: for each person, everything that can be learned (network weights, logistic
regression, rule thresholds, decision thresholds) is learned from the other people only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from formguard import pushup
from formguard.config import FormGuardConfig
from formguard.data.config import DatasetsConfig
from formguard.data.sources.mendeley import DATASET
from formguard.data.video_keypoints import VideoKeypoints
from formguard.features import View
from formguard.form_features import measure, rep_channels, resample
from formguard.form_model import (
    NETWORKS,
    FormClassifierConfig,
    Scaler,
    best_threshold,
    fit_logistic,
    predict_logistic,
    predict_network,
    train_network,
)
from formguard.labelling import UNCLEAR, LabelRep
from formguard.pushup import PushupFeatureExtractor, PushupFeatures
from formguard.reps import Rep, rest_pose
from formguard.rules import FormLabel, sustained_min, window_frames

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

ALWAYS_CORRECT = "always correct"
PREVIOUS_RULES = "previous rules"  # elbow angle for depth, hand-set limits
TUNED_PREVIOUS = "previous rules, retuned"  # the same measurements, limits learned from the labels
NEW_RULES = "new rules"  # what the demo uses now: shoulder height for depth, learned limits
LOGISTIC = "logistic regression"
METHODS: tuple[str, ...] = (
    ALWAYS_CORRECT,
    PREVIOUS_RULES,
    TUNED_PREVIOUS,
    NEW_RULES,
    LOGISTIC,
    *NETWORKS,
)


@dataclass(frozen=True)
class FormData:
    """Every clearly labelled rep, ready for all methods."""

    rep_ids: tuple[str, ...]
    people: NDArray[np.str_]  # (N,)
    sequences: FloatArray  # (N, T, C) network inputs, NaN = not seen
    measurements: FloatArray  # (N, measurements), see form_features.Measurements
    rule_values: FloatArray  # (N, faults) what the demo's rules measure; higher = worse
    previous_values: FloatArray  # (N, faults) what they measured before Phase 4
    previous_limits: FloatArray  # (faults,)
    truth: BoolArray  # (N, faults)
    correct: BoolArray  # (N,) labelled "correct"
    faults: tuple[str, ...]

    def take(self, keep: BoolArray) -> FormData:
        ids = tuple(r for r, k in zip(self.rep_ids, keep, strict=True) if k)
        return FormData(
            ids,
            self.people[keep],
            self.sequences[keep],
            self.measurements[keep],
            self.rule_values[keep],
            self.previous_values[keep],
            self.previous_limits,
            self.truth[keep],
            self.correct[keep],
            self.faults,
        )


def _rule_rep(
    features: Sequence[PushupFeatures], rep: LabelRep, lead_s: float
) -> Rep[PushupFeatures]:
    """The rep as the live rules would receive it."""
    lead = max(0, rep.start - round(lead_s * rep.fps))
    before = tuple(features[lead : rep.start + 1])
    frames = tuple(features[rep.start : rep.end + 1])
    return Rep(1, frames, rest_pose(before), before, View.SIDE)


def load_form_data(
    reps: Sequence[LabelRep],
    labels: Mapping[str, tuple[str, ...]],
    ds: DatasetsConfig,
    fg: FormGuardConfig,
    cfg: FormClassifierConfig,
) -> FormData:
    """Measure every labelled rep; reps labelled "can't tell" are left out."""
    cache = ds.paths.resolve("keypoints") / DATASET / Path(ds.labelling.model).stem
    rules = fg.pushup.rules
    depth = FormLabel.INSUFFICIENT_DEPTH.value
    videos: dict[str, tuple[VideoKeypoints, list[PushupFeatures]]] = {}
    ids, people, sequences, measured, truth, correct = [], [], [], [], [], []
    values, previous = [], []
    for rep in reps:
        if UNCLEAR in labels.get(rep.rep_id, (UNCLEAR,)):
            continue
        if rep.source not in videos:
            vk = VideoKeypoints.load(cache / f"{rep.source}.npz")
            kp = np.array(vk.keypoints)
            kp[vk.confidence < fg.pose.kpt_conf] = np.nan
            extractor = PushupFeatureExtractor(fg.pushup.min_trunk_lean_deg)
            videos[rep.source] = (
                vk,
                [
                    extractor.compute(kp[i], vk.confidence[i], float(vk.t[i]), View.SIDE)
                    for i in range(len(kp))
                ],
            )
        vk, features = videos[rep.source]
        part = slice(rep.start, rep.end + 1)
        channels = rep_channels(vk.keypoints[part], vk.confidence[part], fg.pose.kpt_conf)
        rule_rep = _rule_rep(features, rep, rules.lockout.top_window_s)
        now = {c.label.value: c.value for c in pushup.assess_rep(rule_rep, rules).checks}
        window = window_frames(rule_rep, rules.depth.min_duration_s)
        before = {**now, depth: sustained_min(rule_rep.series("elbow_angle"), window)}
        ids.append(rep.rep_id)
        people.append(rep.subject)
        sequences.append(resample(channels, cfg.frames))
        measured.append(measure(channels))
        values.append([now[name] for name in cfg.faults])
        previous.append([before[name] for name in cfg.faults])
        truth.append([name in labels[rep.rep_id] for name in cfg.faults])
        correct.append(FormLabel.CORRECT in labels[rep.rep_id])
    return FormData(
        tuple(ids),
        np.array(people),
        np.stack(sequences),
        np.array(measured, dtype=np.float64),
        np.array(values, dtype=np.float64),
        np.array(previous, dtype=np.float64),
        np.array([cfg.previous_rules[name] for name in cfg.faults]),
        np.array(truth, dtype=bool),
        np.array(correct, dtype=bool),
        tuple(cfg.faults),
    )


# --------------------------------------------------------------------------- methods

Scorer = Callable[[FormData, FormData], FloatArray]  # (train, test) -> (N_test, faults) scores


def _score_logistic(cfg: FormClassifierConfig) -> Scorer:
    def score(train: FormData, test: FormData) -> FloatArray:
        scaler = Scaler.fit(train.measurements)
        weights = fit_logistic(
            scaler.apply(train.measurements), train.truth.astype(np.float64), cfg.training
        )
        return predict_logistic(weights, scaler.apply(test.measurements))

    return score


def _score_network(kind: str, cfg: FormClassifierConfig, seeds: Sequence[int]) -> Scorer:
    def score(train: FormData, test: FormData) -> FloatArray:
        scaler = Scaler.fit(train.sequences)
        x, y = scaler.apply(train.sequences), train.truth.astype(np.float64)
        nets = [train_network(kind, x, y, cfg.training, seed) for seed in seeds]
        return predict_network(nets, scaler.apply(test.sequences))

    return score


def scorers(cfg: FormClassifierConfig, seeds: Sequence[int]) -> dict[str, Scorer]:
    return {
        TUNED_PREVIOUS: lambda train, test: test.previous_values,
        NEW_RULES: lambda train, test: test.rule_values,
        LOGISTIC: _score_logistic(cfg),
        **{kind: _score_network(kind, cfg, seeds) for kind in NETWORKS},
    }


def person_folds(data: FormData, folds: int, seed: int) -> list[BoolArray]:
    """Test masks of person-grouped folds. People with the rarest faults are dealt out first, so
    that every fold gets some of them."""
    rng = np.random.default_rng(seed)
    people = rng.permutation(np.unique(data.people))
    counts = {p: data.truth[data.people == p].sum(axis=0) for p in people}
    carriers = np.array([sum(counts[p][f] > 0 for p in people) for f in range(len(data.faults))])

    def rarity(person: str) -> float:
        have = carriers[counts[person] > 0]
        return float(have.min()) if have.size else float("inf")

    order = sorted(people, key=rarity)  # stable: people without faults stay shuffled
    return [np.isin(data.people, order[k::folds]) for k in range(folds)]


def out_of_fold(data: FormData, score: Scorer, folds: int, seed: int) -> FloatArray:
    out = np.full(data.truth.shape, np.nan)
    for test in person_folds(data, folds, seed):
        out[test] = score(data.take(~test), data.take(test))
    return out


def choose_thresholds(scores: FloatArray, truth: BoolArray) -> FloatArray:
    return np.array([best_threshold(scores[:, f], truth[:, f]) for f in range(truth.shape[1])])


def predict_person(data: FormData, person: str, cfg: FormClassifierConfig) -> dict[str, BoolArray]:
    """Every method's verdicts on one person, learned from the other people only."""
    test = data.people == person
    train, hidden = data.take(~test), data.take(test)
    previous = np.nan_to_num(hidden.previous_values, nan=-np.inf)
    verdicts = {
        ALWAYS_CORRECT: np.zeros_like(hidden.truth),
        PREVIOUS_RULES: previous > data.previous_limits,
    }
    once = scorers(cfg, cfg.training.seeds[:1])  # one network is enough to choose a threshold
    for name, score in scorers(cfg, cfg.training.seeds).items():
        inner = out_of_fold(train, once[name], cfg.evaluation.inner_folds, cfg.evaluation.seed)
        thresholds = choose_thresholds(inner, train.truth)
        verdicts[name] = np.nan_to_num(score(train, hidden), nan=-np.inf) >= thresholds
    return verdicts


# --------------------------------------------------------------------------- metrics


@dataclass(frozen=True)
class FaultScore:
    precision: float  # of the reps it criticises, how many have the fault
    recall: float  # of the reps with the fault, how many it finds
    f1: float


def fault_score(said: BoolArray, truth: BoolArray) -> FaultScore:
    hits, flagged, real = int((said & truth).sum()), int(said.sum()), int(truth.sum())
    return FaultScore(
        precision=hits / flagged if flagged else float("nan"),
        recall=hits / real if real else float("nan"),
        f1=2 * hits / (flagged + real) if flagged + real else float("nan"),
    )


def mean_f1(said: BoolArray, truth: BoolArray) -> float:
    """The main score: F1 averaged over the faults, so that rare faults count as much."""
    scores = [fault_score(said[:, f], truth[:, f]).f1 for f in range(truth.shape[1])]
    known = [s for s in scores if np.isfinite(s)]
    return float(np.mean(known)) if known else float("nan")


def exact_share(said: BoolArray, truth: BoolArray) -> float:
    """Share of reps with exactly the right verdict on every fault."""
    return float((said == truth).all(axis=1).mean())


def false_criticism(said: BoolArray, correct: BoolArray) -> float:
    """Share of correct reps that get criticised."""
    return float(said[correct].any(axis=1).mean())


def bootstrap_people(
    people: NDArray[np.str_],
    statistic: Callable[[NDArray[np.int64]], float],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    """95 % interval of ``statistic(rep indices)`` when whole people are resampled."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(people == p) for p in np.unique(people)]
    values = []
    for _ in range(samples):
        pick = rng.integers(0, len(members), len(members))
        values.append(statistic(np.concatenate([members[i] for i in pick])))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
