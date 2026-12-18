"""Build the gym pose fine-tuning set (YOLO pose format) from Roboflow + Penn Action.

Output: data/pose/gym_pose/{images,labels}/{train,val,test}, used by configs/gym_pose.yaml,
plus manifest.csv (source dataset, exercise and video of every image, for evaluation).
The train and val labels are then completed with the pretrained model's predictions
(`pseudo_labels` in configs/datasets.yaml). The output folder is rebuilt on every run.

    uv run python scripts/prepare_pose_data.py
    # ablation: the dataset labels only, for the `labels_only` fine-tuning variant
    uv run python scripts/prepare_pose_data.py --no-pseudo-labels \\
        --out data/pose/gym_pose_labels_only
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
from pathlib import Path

from formguard.config import REPO_ROOT, load_config
from formguard.data.config import (
    DEFAULT_DATASETS_CONFIG,
    PseudoLabelConfig,
    load_datasets_config,
)
from formguard.data.pseudo_labels import (
    PSEUDO_LABEL_SPLITS,
    PseudoLabelStats,
    pseudo_label_split,
)
from formguard.data.sources import penn_action, roboflow
from formguard.data.yolo_pose import MANIFEST_NAME, ManifestRow, write_manifest
from formguard.pose import PoseEstimator


def reset_output(path: Path) -> None:
    """Delete and recreate the derived output folder (only ever inside the repo's data/)."""
    data_root = (REPO_ROOT / "data").resolve()
    resolved = path.resolve()
    if data_root not in resolved.parents:
        raise SystemExit(f"Refusing to delete {resolved}: not inside {data_root}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def add_pseudo_labels(out: Path, cfg: PseudoLabelConfig) -> PseudoLabelStats:
    """Complete the train/val labels with the pretrained model (see data/pseudo_labels.py)."""
    pose = dataclasses.replace(
        load_config().pose,
        model=cfg.model,
        fallback_model=cfg.model,
        device=cfg.device,
        imgsz=cfg.imgsz,
        det_conf=min(0.25, cfg.min_person_conf),  # low: the labelled person must be found
        max_det=10,
    )
    estimator = PoseEstimator(pose)
    total = PseudoLabelStats()
    for split in PSEUDO_LABEL_SPLITS:
        stats = pseudo_label_split(out, split, estimator.detect, cfg)
        print(f"[pseudo_labels] {split}: {stats.summary()}")
        total.merge(stats)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    parser.add_argument("--out", type=Path, help="output folder (default: paths.pose)")
    parser.add_argument(
        "--no-pseudo-labels", action="store_true", help="keep the dataset labels only"
    )
    args = parser.parse_args()
    ds = load_datasets_config(args.datasets_config)
    out = ds.paths.resolve("pose") if args.out is None else REPO_ROOT / args.out
    reset_output(out)

    totals = {"train": 0, "val": 0, "test": 0}
    manifest: list[ManifestRow] = []
    rf_raw = ds.raw_dir(ds.roboflow.dir)
    if rf_raw.is_dir():
        export, report = roboflow.discover(rf_raw, ds.roboflow)
        if export is not None:
            counts = roboflow.convert_to_yolo(export, out, report, manifest)
            totals = {k: totals[k] + counts[k] for k in totals}
            report.notes.append(f"images per split {counts}")
        print(report.summary())
    else:
        print(f"[roboflow] skipped: {rf_raw} not found")

    penn_raw = ds.raw_dir(ds.penn_action.dir)
    if penn_raw.is_dir():
        videos, report = penn_action.discover(penn_raw, ds.penn_action)
        counts = penn_action.convert_to_yolo(
            videos, out, ds.penn_action, ds.splits.seed, report, manifest
        )
        totals = {k: totals[k] + counts[k] for k in totals}
        report.notes.append(f"images per split {counts}")
        print(report.summary())
    else:
        print(f"[penn_action] skipped: {penn_raw} not found")

    write_manifest(out / MANIFEST_NAME, manifest)
    if ds.pseudo_labels.enabled and not args.no_pseudo_labels:
        add_pseudo_labels(out, ds.pseudo_labels)
    else:
        print("[pseudo_labels] off: dataset labels only")
    print(f"\nGym pose dataset in {out}: {totals}")
    if totals["val"] == 0:
        print("WARNING: no validation images; fine-tuning needs at least a val split.")


if __name__ == "__main__":
    main()
