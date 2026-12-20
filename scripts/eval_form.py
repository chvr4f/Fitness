"""Compare the push-up rules with trained classifiers on people they have never seen.

Leave-one-person-out on the manual labels (scripts/label_reps.py); about 2-3 minutes. Writes
form_eval.md, results.json and form_eval.png to reports/form_eval/, and prints the rule limits
learned from everyone, which belong in configs/formguard.yaml::

    uv run python scripts/eval_form.py
"""

from __future__ import annotations

import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from formguard.config import REPO_ROOT, load_config
from formguard.data.config import load_datasets_config
from formguard.form_eval import (
    ALWAYS_CORRECT,
    METHODS,
    NEW_RULES,
    PREVIOUS_RULES,
    FormData,
    bootstrap_people,
    choose_thresholds,
    exact_share,
    false_criticism,
    fault_score,
    load_form_data,
    mean_f1,
    predict_person,
)
from formguard.form_model import DEFAULT_FORM_CONFIG, FormClassifierConfig, load_form_config
from formguard.labelling import CHOICES, LabelStore, load_rep_list

BoolArray = NDArray[np.bool_]
TITLES = {c.value: c.title for c in CHOICES}
NAMES = {"cnn": "1D-CNN", "gru": "GRU"}  # others are shown as they are
BLUE, GREY = "#257de0", "#9a9a9a"  # the demo's method stands out
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


@functools.cache
def load(config: Path) -> tuple[FormData, FormClassifierConfig]:
    cfg, ds = load_form_config(config), load_datasets_config()
    label_file = REPO_ROOT / cfg.labels
    if not label_file.exists():
        raise SystemExit(f"{label_file} not found: label the reps first (scripts/label_reps.py)")
    reps = load_rep_list(ds.labelling.path / "reps.csv")
    return load_form_data(reps, LabelStore(label_file).labels, ds, load_config(), cfg), cfg


def evaluate_person(config: Path, person: str) -> tuple[str, dict[str, BoolArray]]:
    torch.set_num_threads(1)  # the processes share the cores
    data, cfg = load(config)
    return person, predict_person(data, person, cfg)


def collect(
    data: FormData, said: dict[str, BoolArray], cfg: FormClassifierConfig
) -> dict[str, Any]:
    ev, truth = cfg.evaluation, data.truth
    methods = {}
    for name, v in said.items():

        def score(i: NDArray[np.int64], v: BoolArray = v) -> float:
            return mean_f1(v[i], truth[i])

        def gain(i: NDArray[np.int64], v: BoolArray = v) -> float:
            return mean_f1(v[i], truth[i]) - mean_f1(said[NEW_RULES][i], truth[i])

        everyone = np.arange(len(truth))
        methods[name] = {
            "mean_f1": mean_f1(v, truth),
            "mean_f1_ci": bootstrap_people(data.people, score, ev.bootstrap, ev.seed),
            "minus_new_rules": gain(everyone),
            "minus_new_rules_ci": bootstrap_people(data.people, gain, ev.bootstrap, ev.seed),
            "exact": exact_share(v, truth),
            "false_criticism": false_criticism(v, data.correct),
            "faults": {
                f: vars(fault_score(v[:, k], truth[:, k])) for k, f in enumerate(data.faults)
            },
        }
    return {
        "reps": len(truth),
        "people": len(np.unique(data.people)),
        "correct": int(data.correct.sum()),
        "faults": {
            f: {"reps": int(truth[:, k].sum()), "people": len(np.unique(data.people[truth[:, k]]))}
            for k, f in enumerate(data.faults)
        },
        "methods": methods,
        "limits": dict(
            zip(data.faults, choose_thresholds(data.rule_values, truth).tolist(), strict=True)
        ),
    }


def _share(value: float) -> str:
    return f"{value:.0%}" if np.isfinite(value) else "-"


def report(results: dict[str, Any]) -> str:
    counts = ", ".join(
        f"{TITLES[f].lower()} {c['reps']} ({c['people']} people)"
        for f, c in results["faults"].items()
    )
    lines = [
        "# Push-up form: rules against trained classifiers",
        "",
        f"{results['reps']} hand-labelled side-view push-ups of {results['people']} people: "
        f"{results['correct']} correct, {counts}. A rep can have several faults.",
        "",
        "Every person is judged by a model or limit that was learned from the other people only.",
        "**Mean F1** is the main score: it rewards finding the faults and punishes false alarms,",
        "and every fault counts the same. Intervals: 95 %, resampling whole people.",
        "",
        "| Method | Mean F1 | Compared with the new rules | Correct reps criticised | "
        "Whole verdict right |",
        "|---|---|---|---|---|",
    ]
    for name, m in results["methods"].items():
        low, high = m["mean_f1_ci"]
        d_low, d_high = m["minus_new_rules_ci"]
        versus = f"{m['minus_new_rules']:+.2f} ({d_low:+.2f} to {d_high:+.2f})"
        row = (
            NAMES.get(name, name),
            f"{m['mean_f1']:.2f} ({low:.2f} to {high:.2f})",
            "" if name == NEW_RULES else versus,
            _share(m["false_criticism"]),
            _share(m["exact"]),
        )
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Per fault", "", "Found = share of the faulty reps that are reported. ", ""]
    lines[-2] += "Right = share of the reports that are true."
    titles = [TITLES[f] for f in results["faults"]]
    lines += [
        "| Method | " + " | ".join(f"{t}: found / right" for t in titles) + " |",
        "|---|" + "---|" * len(titles),
    ]
    for name, m in results["methods"].items():
        if name == ALWAYS_CORRECT:
            continue
        cells = [f"{_share(s['recall'])} / {_share(s['precision'])}" for s in m["faults"].values()]
        lines.append(f"| {NAMES.get(name, name)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def chart(results: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = {k: m for k, m in results["methods"].items() if k != ALWAYS_CORRECT}
    order = sorted(methods, key=lambda k: methods[k]["mean_f1"])
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(order) + 1.4), dpi=150)
    for y, name in enumerate(order):
        m, color = methods[name], BLUE if name == NEW_RULES else GREY
        ax.plot(m["mean_f1_ci"], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(m["mean_f1"], y, s=64, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(
            f"{m['mean_f1']:.2f}", (m["mean_f1"], y), (0, 7), textcoords="offset points",
            ha="center", color=TEXT, fontsize=9,
        )  # fmt: skip
    labels = [NAMES.get(k, k) + (" (in the demo)" if k == NEW_RULES else "") for k in order]
    ax.set_yticks(range(len(order)), labels, color=TEXT, fontsize=9)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean F1 over three faults, with 95 % interval", color=TEXT_2, fontsize=9)
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=8.5)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    title = f"Finding push-up mistakes in {results['people']} people, each unseen in training"
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", x=0.0)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_FORM_CONFIG)
    parser.add_argument("--workers", type=int, default=4, help="processes (default 4)")
    args = parser.parse_args()

    data, cfg = load(args.config)
    people = sorted(np.unique(data.people), key=lambda p: int((data.people == p).sum()))
    said = {name: np.zeros_like(data.truth) for name in METHODS}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = pool.map(functools.partial(evaluate_person, args.config), people)
        for n, (person, verdicts) in enumerate(jobs, 1):
            for name, verdict in verdicts.items():
                said[name][data.people == person] = verdict
            print(f"[{n}/{len(people)}] {person}", flush=True)

    results = collect(data, said, cfg)
    out = REPO_ROOT / cfg.report_dir
    out.mkdir(parents=True, exist_ok=True)
    text = report(results)
    (out / "form_eval.md").write_text(text, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    chart(results, out / "form_eval.png")
    print(f"\n{text}\nRule limits learned from everyone (configs/formguard.yaml, pushup.rules):")
    for fault, limit in results["limits"].items():
        print(f"  {fault}: {limit:.3g}")
    old, new = (results["methods"][k]["mean_f1"] for k in (PREVIOUS_RULES, NEW_RULES))
    print(f"Mean F1 {old:.2f} -> {new:.2f}. Report: {out}")


if __name__ == "__main__":
    main()
