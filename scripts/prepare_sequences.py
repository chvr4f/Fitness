"""Convert form datasets into per-rep keypoint samples + subject-wise splits.

Outputs (in data/sequences/):
    <dataset>.npz   samples in the common format (see formguard.data.samples)
    splits.csv      train/val/test split and CV fold for every sample of every dataset
    report.txt      label counts per split, with warnings

Examples::

    uv run python scripts/prepare_sequences.py                         # every downloaded dataset
    uv run python scripts/prepare_sequences.py --dataset zenodo_skeleton
    uv run python scripts/prepare_sequences.py --dataset mendeley --device mps --limit 5

Mendeley videos go through the pose model once; keypoints are cached in data/keypoints/.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import logging
from pathlib import Path

from formguard.config import DEFAULT_CONFIG_PATH, load_config
from formguard.data.config import DEFAULT_DATASETS_CONFIG, load_datasets_config
from formguard.data.samples import Sample, load_samples, save_samples
from formguard.data.sources import binus, mendeley, zenodo_skeleton
from formguard.data.splits import SplitRow, assign_splits, split_report, write_splits
from formguard.pose import PoseEstimator

DATASETS = ("zenodo_skeleton", "mendeley", "binus")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    parser.add_argument("--device", help="pose model device override (cpu, mps, cuda:0)")
    parser.add_argument("--model", help="pose model weights override")
    parser.add_argument("--limit", type=int, default=0, help="only the first N files (testing)")
    args = parser.parse_args()

    fg = load_config(args.config)
    overrides = {k: v for k, v in (("device", args.device), ("model", args.model)) if v}
    if overrides:
        fg = dataclasses.replace(fg, pose=dataclasses.replace(fg.pose, **overrides))
    ds = load_datasets_config(args.datasets_config)
    out_dir = ds.paths.resolve("sequences")

    @functools.cache
    def estimator() -> PoseEstimator:
        print(f"Loading pose model {fg.pose.model} on {fg.pose.device} ...")
        loaded = PoseEstimator(fg.pose)
        if loaded.model_name != Path(fg.pose.model).stem:
            # The keypoint cache is named after the model: never fill it with another one's.
            raise SystemExit(f"{fg.pose.model} not found (choose another one with --model)")
        return loaded

    model_name = Path(fg.pose.model).stem
    wanted = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in wanted:
        folder = getattr(ds, name).dir
        raw = ds.raw_dir(folder)
        if not raw.is_dir():
            print(f"[{name}] skipped: {raw} not found (see README 'Datasets')")
            continue
        samples: list[Sample]
        if name == "zenodo_skeleton":
            clips, report = zenodo_skeleton.discover(raw, ds.zenodo_skeleton)
            clips = clips[: args.limit] if args.limit else clips
            samples = zenodo_skeleton.convert(clips, ds, fg, report)
        elif name == "mendeley":
            videos, report = mendeley.discover(raw, ds.mendeley)
            videos = videos[: args.limit] if args.limit else videos
            samples = mendeley.convert(videos, ds, fg, estimator, model_name, report, print)
        else:
            images, report = binus.discover(raw, ds.binus)
            images = images[: args.limit] if args.limit else images
            samples = binus.convert(images, fg, estimator, report, print)
        print(report.summary())
        if samples:
            path = out_dir / f"{name}.npz"
            save_samples(path, samples)
            print(f"[{name}] saved {len(samples)} samples to {path}")

    # Splits are recomputed for every dataset file present, so partial runs keep the others.
    rows: list[SplitRow] = []
    for npz in sorted(out_dir.glob("*.npz")):
        rows += assign_splits(load_samples(npz), ds.splits)
    if not rows:
        print("No samples yet: download datasets first (see README 'Datasets').")
        return
    write_splits(out_dir / "splits.csv", rows)
    report_text = split_report(rows)
    (out_dir / "report.txt").write_text(report_text + "\n")
    print("\n" + report_text)
    print(f"\nSplits written to {out_dir / 'splits.csv'}")


if __name__ == "__main__":
    main()
