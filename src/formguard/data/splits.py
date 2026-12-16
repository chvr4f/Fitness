"""Train/val/test splits and cross-validation folds that never mix subjects.

Every sample of one subject lands in the same split and fold, so test scores measure how well
a model generalises to *new people*. Samples without a subject id each form their own group.

Assignment, in order:

1. A label seen in only one subject: that subject goes to **train** (otherwise the model could
   never learn the label). It cannot be evaluated on unseen people; the report warns about it.
2. Rare labels first: if a label has >= 3 subjects, test and val each get one of them;
   with exactly 2, test gets one. This keeps every class represented in evaluation.
3. Remaining subjects are shuffled (seeded) and fill test, then val, up to the configured
   fractions; the rest is train.

Datasets that ship their own train/test split (Binus) keep it; val is carved from train.
Folds are assigned by balancing sample counts across ``k`` groups of subjects.
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from formguard.data.config import SplitsConfig
from formguard.data.samples import Sample

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitRow:
    dataset: str
    index: int  # row in the dataset's .npz
    subject_id: str
    label: str
    split: str
    fold: int


def _groups(samples: Sequence[Sample]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        groups[s.subject_id or f"__sample_{i}"].append(i)
    return dict(groups)


def _assign_folds(
    groups: dict[str, list[int]], folds: int, rng: random.Random
) -> dict[str, int]:
    names = list(groups)
    rng.shuffle(names)
    names.sort(key=lambda g: len(groups[g]), reverse=True)  # stable: big groups first
    sizes = [0] * folds
    fold_of: dict[str, int] = {}
    for g in names:
        target = min(range(folds), key=lambda k: sizes[k])
        fold_of[g] = target
        sizes[target] += len(groups[g])
    return fold_of


def _predefined_split(
    samples: Sequence[Sample], cfg: SplitsConfig, rng: random.Random
) -> dict[int, str]:
    """Keep the dataset's own train/test; carve val out of train, stratified by label."""
    split_of = {i: ("test" if s.split == "test" else "train") for i, s in enumerate(samples)}
    by_label: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        if split_of[i] == "train":
            by_label[s.label].append(i)
    for indices in by_label.values():
        rng.shuffle(indices)
        for i in indices[: round(len(indices) * cfg.val_fraction)]:
            split_of[i] = "val"
    return split_of


def _subject_split(
    samples: Sequence[Sample], groups: dict[str, list[int]], cfg: SplitsConfig, rng: random.Random
) -> dict[str, str]:
    labels_of = {g: {samples[i].label for i in idx} for g, idx in groups.items()}
    groups_with: dict[str, list[str]] = defaultdict(list)
    for g, labels in labels_of.items():
        for label in labels:
            groups_with[label].append(g)

    split_of: dict[str, str] = {}
    # 1. Labels that only one subject has: keep them learnable.
    for gs in groups_with.values():
        if len(gs) == 1:
            split_of[gs[0]] = "train"
    # 2. Rare labels first: make sure test (and val) contain them.
    for label in sorted(groups_with, key=lambda lb: (len(groups_with[lb]), lb)):
        gs = groups_with[label]
        if len(gs) < 2:
            continue
        wanted = ["test", "val"] if len(gs) >= 3 else ["test"]
        have = {split_of[g] for g in gs if g in split_of}
        free = [g for g in sorted(gs) if g not in split_of]
        rng.shuffle(free)
        for split in wanted:
            if split not in have and free:
                split_of[free.pop()] = split
                have.add(split)
    # 3. Fill the remaining subjects up to the target fractions.
    total = len(samples)
    count: Counter[str] = Counter()
    for g, split in split_of.items():
        count[split] += len(groups[g])
    rest = sorted(g for g in groups if g not in split_of)
    rng.shuffle(rest)
    for g in rest:
        if count["test"] < cfg.test_fraction * total:
            split = "test"
        elif count["val"] < cfg.val_fraction * total:
            split = "val"
        else:
            split = "train"
        split_of[g] = split
        count[split] += len(groups[g])
    return split_of


def assign_splits(samples: Sequence[Sample], cfg: SplitsConfig) -> list[SplitRow]:
    """Split one dataset's samples (indices refer to positions in ``samples``)."""
    rng = random.Random(cfg.seed)
    groups = _groups(samples)
    fold_of = _assign_folds(groups, cfg.folds, rng)
    group_of = {i: g for g, idx in groups.items() for i in idx}
    if any(s.split for s in samples):
        split_by_index = _predefined_split(samples, cfg, rng)
    else:
        by_group = _subject_split(samples, groups, cfg, rng)
        split_by_index = {i: by_group[group_of[i]] for i in range(len(samples))}
    return [
        SplitRow(
            dataset=s.dataset,
            index=i,
            subject_id=s.subject_id,
            label=s.label,
            split=split_by_index[i],
            fold=fold_of[group_of[i]],
        )
        for i, s in enumerate(samples)
    ]


def split_report(rows: Sequence[SplitRow]) -> str:
    """Per-dataset table of label counts per split (subjects in brackets) plus warnings."""
    lines: list[str] = []
    for dataset in sorted({r.dataset for r in rows}):
        ds = [r for r in rows if r.dataset == dataset]
        labels = sorted({r.label for r in ds})
        lines.append(f"{dataset}: {len(ds)} samples")
        lines.append(f"  {'label':<24}" + "".join(f"{s:>16}" for s in SPLITS))
        for label in labels:
            cells = []
            for split in SPLITS:
                sel = [r for r in ds if r.label == label and r.split == split]
                subjects = {r.subject_id for r in sel if r.subject_id}
                cell = f"{len(sel)}" + (f" ({len(subjects)} subj)" if subjects else "")
                cells.append(f"{cell:>16}")
            lines.append(f"  {label:<24}" + "".join(cells))
        for label in labels:
            subjects = {r.subject_id for r in ds if r.label == label and r.subject_id}
            in_test = any(r.label == label and r.split == "test" for r in ds)
            if subjects and len(subjects) < 2:
                lines.append(
                    f"  WARNING: '{label}' comes from a single subject ({next(iter(subjects))}): "
                    "kept in train, cannot be tested on unseen people"
                )
            elif not in_test:
                lines.append(f"  WARNING: no '{label}' samples in the test split")
        if not any(r.subject_id for r in ds):
            lines.append(
                "  NOTE: no subject ids; the dataset's own split is used and the same people "
                "may appear in train and test, so its scores are optimistic"
            )
    return "\n".join(lines)


def write_splits(path: Path, rows: Sequence[SplitRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "index", "subject_id", "label", "split", "fold"])
        for r in rows:
            writer.writerow([r.dataset, r.index, r.subject_id, r.label, r.split, r.fold])


def read_splits(path: Path) -> list[SplitRow]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            SplitRow(
                dataset=row["dataset"],
                index=int(row["index"]),
                subject_id=row["subject_id"],
                label=row["label"],
                split=row["split"],
                fold=int(row["fold"]),
            )
            for row in csv.DictReader(fh)
        ]
