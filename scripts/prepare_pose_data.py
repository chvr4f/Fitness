"""Build the gym pose fine-tuning set (YOLO pose format) from Roboflow + Penn Action squats.

Output: data/pose/gym_pose/{images,labels}/{train,val,test}, used by configs/gym_pose.yaml.
The output folder is rebuilt from scratch on every run.

    uv run python scripts/prepare_pose_data.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from formguard.config import REPO_ROOT
from formguard.data.config import DEFAULT_DATASETS_CONFIG, load_datasets_config
from formguard.data.sources import penn_action, roboflow


def reset_output(path: Path) -> None:
    """Delete and recreate the derived output folder (only ever inside the repo's data/)."""
    data_root = (REPO_ROOT / "data").resolve()
    resolved = path.resolve()
    if data_root not in resolved.parents:
        raise SystemExit(f"Refusing to delete {resolved}: not inside {data_root}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    args = parser.parse_args()
    ds = load_datasets_config(args.datasets_config)
    out = ds.paths.resolve("pose")
    reset_output(out)

    totals = {"train": 0, "val": 0, "test": 0}
    rf_raw = ds.raw_dir(ds.roboflow.dir)
    if rf_raw.is_dir():
        export, report = roboflow.discover(rf_raw, ds.roboflow)
        if export is not None:
            counts = roboflow.convert_to_yolo(export, out, report)
            totals = {k: totals[k] + counts[k] for k in totals}
            report.notes.append(f"images per split {counts}")
        print(report.summary())
    else:
        print(f"[roboflow] skipped: {rf_raw} not found")

    penn_raw = ds.raw_dir(ds.penn_action.dir)
    if penn_raw.is_dir():
        videos, report = penn_action.discover(penn_raw, ds.penn_action)
        counts = penn_action.convert_to_yolo(videos, out, ds.penn_action, ds.splits.seed, report)
        totals = {k: totals[k] + counts[k] for k in totals}
        report.notes.append(f"images per split {counts}")
        print(report.summary())
    else:
        print(f"[penn_action] skipped: {penn_raw} not found")

    print(f"\nGym pose dataset in {out}: {totals}")
    if totals["val"] == 0:
        print("WARNING: no validation images; fine-tuning needs at least a val split.")


if __name__ == "__main__":
    main()
