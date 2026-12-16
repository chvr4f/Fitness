"""Check what is in data/raw/ before converting: counts, parsed metadata and problems.

Fast (no pose model, no copying). Run it after downloading datasets::

    uv run python scripts/check_raw_data.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from formguard.data.config import DEFAULT_DATASETS_CONFIG, load_datasets_config
from formguard.data.sources import binus, mendeley, penn_action, roboflow, zenodo_skeleton


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    args = parser.parse_args()
    ds = load_datasets_config(args.datasets_config)

    checks = [
        ("zenodo_skeleton", ds.zenodo_skeleton.dir),
        ("mendeley", ds.mendeley.dir),
        ("binus", ds.binus.dir),
        ("penn_action", ds.penn_action.dir),
        ("roboflow", ds.roboflow.dir),
    ]
    for name, folder in checks:
        raw = ds.raw_dir(folder)
        print(f"\n=== {name}  ({raw})")
        if not raw.is_dir():
            print("  not downloaded (folder missing) - see README 'Datasets'")
            continue
        if name == "zenodo_skeleton":
            clips, report = zenodo_skeleton.discover(raw, ds.zenodo_skeleton)
            counts = Counter(ds.zenodo_skeleton.labels[c.class_token] for c in clips)
            report.notes.append(
                f"labels {dict(counts)}; subjects {len({c.subject for c in clips})}"
            )
        elif name == "mendeley":
            videos, report = mendeley.discover(raw, ds.mendeley)
            report.notes.append(f"quality {dict(Counter(v.quality for v in videos))}")
        elif name == "binus":
            images, report = binus.discover(raw, ds.binus)
            report.notes.append(f"labels {dict(Counter((i.split, i.label) for i in images))}")
        elif name == "penn_action":
            pvideos, report = penn_action.discover(raw, ds.penn_action)
            report.notes.append(
                f"train videos {sum(v.is_train for v in pvideos)}, "
                f"test videos {sum(not v.is_train for v in pvideos)}"
            )
        else:
            export, report = roboflow.discover(raw, ds.roboflow)
            if export is not None:
                report.notes.append(f"splits {sorted(export.splits)}")
        print(report.summary())


if __name__ == "__main__":
    main()
