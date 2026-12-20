"""Form classifier: features, training pieces and the leave-one-person-out evaluation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from synth import PushupSpec, default_conf, pushup_at

from formguard.config import ConfigError
from formguard.form_eval import (
    METHODS,
    NEW_RULES,
    FormData,
    bootstrap_people,
    false_criticism,
    fault_score,
    mean_f1,
    person_folds,
    predict_person,
)
from formguard.form_features import CHANNELS, measure, rep_channels, resample
from formguard.form_model import (
    FormClassifierConfig,
    Scaler,
    best_threshold,
    fit_logistic,
    load_form_config,
    predict_logistic,
    predict_network,
    train_network,
)


@pytest.fixture(scope="module")
def cfg() -> FormClassifierConfig:
    base = load_form_config()
    quick = dataclasses.replace(base.training, steps=60, seeds=(0,))
    return dataclasses.replace(base, training=quick)


def channels_of(spec: PushupSpec, scale: float = 1.0, shift: float = 0.0) -> np.ndarray:
    depth = np.sin(np.linspace(0, np.pi, 30))
    kp = np.stack([pushup_at(spec, float(s)) for s in depth]) * scale + shift
    return rep_channels(kp, np.tile(default_conf("side"), (30, 1)), 0.5)


# --------------------------------------------------------------------------- features


def test_features_ignore_direction_distance_and_place() -> None:
    reference = channels_of(PushupSpec())
    assert reference.shape == (30, len(CHANNELS))
    np.testing.assert_allclose(channels_of(PushupSpec(), scale=0.5, shift=70.0), reference)
    # The far arm is drawn 4 px beside the near one, so mirroring is not exact to the last digit.
    np.testing.assert_allclose(channels_of(PushupSpec(facing=-1.0)), reference, atol=0.05)


def test_measurements_see_each_fault() -> None:
    good = measure(channels_of(PushupSpec()))
    shallow = measure(channels_of(PushupSpec(bottom_elbow_deg=130.0)))
    assert shallow.lowest_shoulder > good.lowest_shoulder + 0.05
    assert shallow.lowest_elbow > good.lowest_elbow + 30
    assert measure(channels_of(PushupSpec(hip_bend_deg=25.0))).highest_bend > 20
    assert measure(channels_of(PushupSpec(hip_bend_deg=-25.0))).lowest_bend < -20
    assert abs(good.highest_bend) < 1


def test_hidden_joints_become_gaps_that_resampling_fills() -> None:
    kp = np.stack([pushup_at(PushupSpec(), s) for s in np.linspace(0, 1, 20)])
    conf = np.tile(default_conf("side"), (20, 1))
    conf[5:9] = 0.1
    channels = rep_channels(kp, conf, 0.5)
    assert np.isnan(channels[5:9]).all()
    assert np.isfinite(resample(channels, 32)).all()
    assert np.isnan(resample(np.full((20, 3), np.nan), 32)).all()


# --------------------------------------------------------------------------- learning


def test_best_threshold() -> None:
    truth = np.array([False, False, False, True, True])
    assert best_threshold(np.array([1.0, 2.0, 3.0, 5.0, 6.0]), truth) == 4.0
    assert best_threshold(np.array([1.0, 2.0, 3.0, 5.0, np.nan]), truth) == 4.0
    assert best_threshold(np.ones(5), np.zeros(5, dtype=bool)) == float("inf")


def test_scaler_handles_unseen_channels() -> None:
    x = np.array([[1.0, np.nan], [3.0, np.nan]])
    with pytest.warns(RuntimeWarning):
        scaled = Scaler.fit(x).apply(x)
    assert np.isfinite(scaled).all() and (scaled[:, 1] == 0).all()


def make_data(people: int = 8, reps: int = 12) -> FormData:
    """Reps whose first fault shows in every input and whose second never occurs for p0."""
    rng = np.random.default_rng(0)
    n = people * reps
    person = np.repeat([f"p{i}" for i in range(people)], reps)
    truth = np.column_stack([np.arange(n) % 3 == 0, (np.arange(n) % 4 == 0) & (person != "p0")])
    signal = truth * 2.0 + rng.normal(0, 0.3, truth.shape)
    sequences = rng.normal(0, 0.3, (n, 32, len(CHANNELS)))
    sequences[:, :, :2] += signal[:, None, :]
    return FormData(
        rep_ids=tuple(f"r{i:03d}" for i in range(n)),
        people=person,
        sequences=sequences,
        measurements=signal,
        rule_values=signal,
        previous_values=signal,
        previous_limits=np.array([5.0, 5.0]),  # far too strict: never reports anything
        truth=truth,
        correct=~truth.any(axis=1),
        faults=("insufficient_depth", "hip_sag"),
    )


@pytest.mark.parametrize("kind", ["cnn", "gru"])
def test_networks_learn_an_easy_pattern(kind: str, cfg: FormClassifierConfig) -> None:
    data = make_data()
    y = data.truth.astype(float)
    net = train_network(kind, data.sequences, y, cfg.training, seed=0)
    said = predict_network([net], data.sequences) > 0.5
    assert (said == data.truth).mean() > 0.95
    again = train_network(kind, data.sequences, y, cfg.training, seed=0)
    np.testing.assert_allclose(
        predict_network([again], data.sequences), predict_network([net], data.sequences)
    )


def test_logistic_regression_learns(cfg: FormClassifierConfig) -> None:
    data = make_data()
    weights = fit_logistic(data.measurements, data.truth.astype(float), cfg.training)
    said = predict_logistic(weights, data.measurements) > 0.5
    assert (said == data.truth).mean() > 0.95


# --------------------------------------------------------------------------- evaluation


def test_folds_keep_people_together_and_spread_rare_faults() -> None:
    data = make_data()
    truth = data.truth.copy()
    truth[:, 1] &= np.isin(data.people, ["p1", "p2", "p3", "p4"])
    folds = person_folds(dataclasses.replace(data, truth=truth), 4, seed=0)
    assert (np.sum(folds, axis=0) == 1).all()
    for test in folds:
        assert not set(data.people[test]) & set(data.people[~test])
        assert truth[test, 1].any()


def test_prediction_never_uses_the_hidden_persons_answers(cfg: FormClassifierConfig) -> None:
    data = make_data()
    verdicts = predict_person(data, "p2", cfg)
    assert set(verdicts) == set(METHODS)
    hidden = data.people == "p2"
    assert (verdicts[NEW_RULES] == data.truth[hidden]).mean() > 0.9
    assert not verdicts["previous rules"].any()
    flipped = data.truth.copy()
    flipped[hidden] = ~flipped[hidden]
    other = predict_person(dataclasses.replace(data, truth=flipped), "p2", cfg)
    for name in METHODS:
        np.testing.assert_array_equal(verdicts[name], other[name])


def test_scores() -> None:
    truth = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], dtype=bool)
    said = np.array([[1, 0], [0, 0], [0, 1], [0, 1]], dtype=bool)
    first = fault_score(said[:, 0], truth[:, 0])
    assert (first.precision, first.recall) == (1.0, 0.5) and first.f1 == pytest.approx(2 / 3)
    assert mean_f1(said, truth) == pytest.approx(2 / 3)
    assert false_criticism(said, ~truth.any(axis=1)) == 1.0
    people = np.array(["a", "a", "b", "b"])
    low, high = bootstrap_people(people, lambda i: mean_f1(said[i], truth[i]), 200, 0)
    assert low <= 2 / 3 <= high


def test_config_needs_a_previous_limit_for_every_fault() -> None:
    with pytest.raises(ConfigError, match="previous_rules"):
        dataclasses.replace(load_form_config(), previous_rules={"hip_sag": 15.0})
