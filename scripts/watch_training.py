"""Live progress of the pose fine-tuning runs, refreshed every few seconds (Ctrl+C to quit;
training keeps running).

    uv run python scripts/watch_training.py
    uv run python scripts/watch_training.py --log-dir logs/ --baseline 0.384

Reads each variant's ``results.csv`` (one row per finished epoch) from the Ultralytics run
folder. With ``--log-dir`` (a folder holding ``train_<variant>.log`` files, the console output
of scripts/train_pose.py) it also shows the batch inside the current epoch. ``--baseline`` is
the pretrained model's pose mAP50-95 on the same validation set, shown for comparison.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path

from formguard.pose_finetune import DEFAULT_FINETUNE_CONFIG, load_finetune_config, repo_path

POSE_MAP = "metrics/mAP50-95(P)"
SPARK = "▁▂▃▄▅▆▇█"
BATCH_LINE = re.compile(
    r"^\s*(?P<epoch>\d+)/(?P<epochs>\d+)\s+\S+G\s.*?(?P<batch>\d+)/(?P<batches>\d+)\s+"
    r"(?P<rate>[\d.]+(?:s/it|it/s))"
)
VAL_LINE = re.compile(r"Class\s+Images.*?(?P<batch>\d+)/(?P<batches>\d+)")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@dataclass
class RunState:
    variant: str
    epochs: int
    maps: list[float]  # validation pose mAP50-95 per finished epoch
    seconds: float  # training time so far (Ultralytics' cumulative "time" column)
    done: bool

    @property
    def epoch_s(self) -> float:
        return self.seconds / len(self.maps) if self.maps else float("nan")

    @property
    def status(self) -> str:
        if self.done:
            early = " (stopped early)" if len(self.maps) < self.epochs else ""
            return f"done{early}"
        return "running" if self.maps else "waiting"


def read_run(run_dir: Path, variant: str, epochs: int, weights: Path) -> RunState:
    results = run_dir / "results.csv"
    maps: list[float] = []
    seconds = 0.0
    if results.exists():
        with results.open(newline="") as fh:
            for row in csv.DictReader(fh):
                row = {k.strip(): v for k, v in row.items()}
                maps.append(float(row[POSE_MAP]))
                seconds = float(row.get("time", seconds) or seconds)
    done = (
        results.exists() and weights.exists() and weights.stat().st_mtime >= results.stat().st_mtime
    )
    return RunState(variant, epochs, maps, seconds, done)


def sparkline(values: list[float], lo: float, hi: float) -> str:
    span = max(hi - lo, 1e-9)
    return "".join(SPARK[min(len(SPARK) - 1, int((v - lo) / span * len(SPARK)))] for v in values)


def current_batch(log: Path) -> str:
    """The latest progress line of a training log, summarised."""
    if not log.exists():
        return ""
    with log.open("rb") as fh:
        fh.seek(max(0, log.stat().st_size - 20000))
        tail = fh.read().decode("utf-8", "replace")
    for line in reversed(re.split(r"[\r\n]+", ANSI.sub("", tail))):
        if m := BATCH_LINE.match(line):
            pct = 100 * int(m["batch"]) / int(m["batches"])
            return (
                f"epoch {m['epoch']}/{m['epochs']}, training batch {m['batch']}/{m['batches']} "
                f"({pct:.0f}%), {m['rate']}"
            )
        if m := VAL_LINE.search(line):
            return f"validating ({m['batch']}/{m['batches']})"
    return ""


def fmt_minutes(seconds: float) -> str:
    if seconds != seconds:  # NaN
        return "-"
    minutes = round(seconds / 60)
    return f"{minutes // 60}h{minutes % 60:02d}" if minutes >= 60 else f"{minutes} min"


def render(states: list[RunState], baseline: float | None, batch: str) -> str:
    known = [s.epoch_s for s in states if s.maps]
    typical = sum(known) / len(known) if known else float("nan")
    lines = [
        "FormGuard pose fine-tuning - live progress (Ctrl+C quits; training keeps running)",
        "",
        f"{'variant':<12} {'status':<20} {'epoch':>7}  {'val pose mAP50-95':<18} "
        f"{'best':<12} {'per epoch':>9}  {'time left (max)':>15}",
    ]
    total_left = 0.0
    for s in states:
        last = f"{s.maps[-1]:.3f}" if s.maps else "-"
        best = f"{max(s.maps):.3f} @{s.maps.index(max(s.maps)) + 1}" if s.maps else "-"
        per = s.epoch_s if s.maps else typical
        left = 0.0 if s.done else (s.epochs - len(s.maps)) * per
        total_left += left if left == left else 0.0
        epoch = f"{len(s.maps)}/{s.epochs}"
        lines.append(
            f"{s.variant:<12} {s.status:<20} {epoch:>7}  {last:<18} {best:<12} "
            f"{fmt_minutes(s.epoch_s):>9}  {fmt_minutes(left) if not s.done else '-':>15}"
        )
    lines += [
        "",
        f"all runs: about {fmt_minutes(total_left)} left at most (early stopping can end sooner)",
    ]
    if batch:
        lines += [f"now: {batch}"]
    if baseline is not None:
        lines += ["", f"pretrained model on the same validation set: {baseline:.3f}"]
    values = [v for s in states for v in s.maps] + ([baseline] if baseline is not None else [])
    if values:
        lo, hi = min(values), max(values)
        lines += ["", "val pose mAP50-95 per epoch (low ▁ ... █ high):"]
        for s in states:
            if s.maps:
                above = sum(v > baseline for v in s.maps) if baseline is not None else None
                note = (
                    f"  ({above}/{len(s.maps)} epochs above pretrained)"
                    if above is not None
                    else ""
                )
                lines.append(f"  {s.variant:<12} {sparkline(s.maps, lo, hi)}{note}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_FINETUNE_CONFIG)
    parser.add_argument("--log-dir", type=Path, help="folder with train_<variant>.log files")
    parser.add_argument("--baseline", type=float, help="pretrained pose mAP50-95 on the val set")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between refreshes")
    parser.add_argument("--once", action="store_true", help="print once and exit")
    args = parser.parse_args()

    cfg = load_finetune_config(args.config)
    project = repo_path(cfg.project)
    try:
        while True:
            states = [
                read_run(project / name, name, v.epochs, cfg.weights_path(name))
                for name, v in cfg.variants.items()
            ]
            running = next((s.variant for s in states if not s.done), None)
            batch = ""
            if args.log_dir is not None and running is not None:
                batch = current_batch(args.log_dir / f"train_{running}.log")
            screen = render(states, args.baseline, batch)
            if args.once:
                print(screen)
                return
            print("\033[H\033[J" + screen, flush=True)
            if all(s.done for s in states):
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
