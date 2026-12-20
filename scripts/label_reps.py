"""Label the side-view push-ups by hand, in the browser.

Opens a page that plays one rep at a time; every answer is saved immediately, so you can stop
(Ctrl+C) and continue later with the same command. Nothing leaves this computer.

Examples::

    uv run python scripts/label_reps.py --person a                  # label (or continue)
    uv run python scripts/label_reps.py --person b --second-person  # a second person, fewer reps
    uv run python scripts/label_reps.py --report                    # counts and agreement

The names end up in public file names (annotations/pushup_side/labels_a.csv), so use a letter
or initials. The rep list is made on the first run and then kept: labels refer to its numbers.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import logging
import webbrowser
from pathlib import Path

from formguard.config import DEFAULT_CONFIG_PATH, load_config
from formguard.data.config import DEFAULT_DATASETS_CONFIG, DatasetsConfig, load_datasets_config
from formguard.data.sources import mendeley
from formguard.label_server import LabelServer
from formguard.labelling import (
    LabelRep,
    LabelStore,
    build_rep_list,
    labels_path,
    load_rep_list,
    save_rep_list,
    summary,
)
from formguard.pose import PoseEstimator


def make_rep_list(ds: DatasetsConfig, config: Path, device: str | None) -> list[LabelRep]:
    cfg = ds.labelling
    fg = load_config(config)
    pose = dataclasses.replace(fg.pose, model=cfg.model, device=device or fg.pose.device)
    fg = dataclasses.replace(fg, pose=pose)

    @functools.cache
    def estimator() -> PoseEstimator:
        loaded = PoseEstimator(fg.pose)
        if loaded.model_name != Path(cfg.model).stem:  # it falls back to another model
            raise SystemExit(f"{cfg.model} not found: make it with scripts/mix_pose.py")
        return loaded

    source = dataclasses.replace(ds.mendeley, exercise_keyword=cfg.exercise_keyword)
    videos, report = mendeley.discover(ds.raw_dir(ds.mendeley.dir), source)
    videos = [v for v in videos if v.view == cfg.view]
    if not videos:
        raise SystemExit(f"No {cfg.view}-view push-up videos found.\n{report.summary()}")
    reps = build_rep_list(videos, ds, fg, estimator, print)
    people = len({v.subject for v in videos})
    print(f"{len(reps)} reps from {len(videos)} videos of {people} people")
    return reps


def print_report(folder: Path, reps: list[LabelRep]) -> None:
    files = sorted(folder.glob("labels_*.csv"))
    if not files:
        print("No labels yet.")
        return
    print(summary(reps, {f.stem.removeprefix("labels_"): LabelStore(f).labels for f in files}))


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--person", metavar="NAME", help="who is labelling: a letter or initials")
    what.add_argument("--report", action="store_true", help="show label counts and agreement")
    parser.add_argument(
        "--second-person",
        action="store_true",
        help="only the first reps (labelling.second_person_reps), to measure agreement",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--device", help="pose model device, if videos still need it (e.g. mps)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    args = parser.parse_args()

    ds = load_datasets_config(args.datasets_config)
    cfg = ds.labelling
    rep_file = cfg.path / "reps.csv"
    if args.report:
        if not rep_file.exists():
            raise SystemExit("Nothing is labelled yet: start with --person a")
        print_report(cfg.path, load_rep_list(rep_file))
        return

    try:
        label_file = labels_path(cfg.path, args.person)
    except ValueError as exc:
        parser.error(f"--person: {exc}")
    if not ds.raw_dir(ds.mendeley.dir).is_dir():
        raise SystemExit("The push-up videos are missing (see README 'Datasets').")
    if rep_file.exists():
        reps = load_rep_list(rep_file)
    else:
        reps = make_rep_list(ds, args.config, args.device)
        save_rep_list(rep_file, reps)
    if args.second_person:
        reps = reps[: cfg.second_person_reps]

    store = LabelStore(label_file)
    try:
        server = LabelServer(args.port, reps, store, ds.raw_dir(ds.mendeley.dir), cfg)
    except OSError as exc:
        raise SystemExit(
            f"Port {args.port} is not free ({exc.strerror}). Is the page already open in another "
            f"Terminal window? Otherwise try --port {args.port + 1}."
        ) from exc
    done = sum(r.rep_id in store.labels for r in reps)
    print(f"Labelling as '{args.person}': {done} of {len(reps)} reps done.")
    print(f"Page: {server.url}   Stop with Ctrl+C (every answer is already saved).")
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    done = sum(r.rep_id in store.labels for r in reps)
    print(f"\n{done} of {len(reps)} reps done. Saved in {label_file}")


if __name__ == "__main__":
    main()
