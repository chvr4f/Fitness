"""Manual push-up labels: the rep list, the label files and the agreement between two people.

Why label by hand: the Mendeley videos only say "good" or "bad" per video, some are labelled both
ways, and "bad" does not say what is wrong. Here a person watches every rep and names the fault.

The rep list hides everything that could influence that person: reps are shuffled, numbered
``r001``, ``r002``, ... and shown without the dataset's label or the detected skeleton.

Files, in ``annotations/pushup_side/`` (text only, never video)::

    reps.csv            rep_id -> video, person, frames and the part of the picture to show
    labels_<name>.csv   rep_id -> labels, one file per labeller
"""

from __future__ import annotations

import csv
import os
import random
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from formguard.config import FormGuardConfig
from formguard.data.config import DatasetsConfig, LabellingConfig
from formguard.data.pushup_segment import cut_pushups, shoulder_height
from formguard.data.sources.mendeley import DATASET, MendeleyVideo
from formguard.data.video_keypoints import VideoKeypoints, cached_video_keypoints
from formguard.pose import PoseEstimator
from formguard.rules import FormLabel

FloatArray = NDArray[np.float64]

UNCLEAR = "unclear"
SEPARATOR = "|"  # between the faults of one rep in the label files
NAME_RE = re.compile(r"[a-z0-9_-]{1,20}")


@dataclass(frozen=True)
class Choice:
    """One answer on the labelling page."""

    key: str  # keyboard key
    value: str  # what is stored
    title: str
    hint: str
    alone: bool  # cannot be combined with other answers: saved as soon as it is pressed


CHOICES: tuple[Choice, ...] = (
    Choice("1", FormLabel.CORRECT, "Correct", "Elbows reach about 90°, body straight", True),
    Choice(
        "2",
        FormLabel.INSUFFICIENT_DEPTH,
        "Too shallow",
        "Elbows never reach about 90°",
        False,
    ),
    Choice(
        "3",
        FormLabel.HIP_SAG,
        "Hips sagging",
        "Hips clearly below a straight line",
        False,
    ),
    Choice(
        "4",
        FormLabel.HIP_PIKE,
        "Hips too high",
        "Hips clearly above a straight line",
        False,
    ),
    Choice(
        "5",
        FormLabel.INCOMPLETE_LOCKOUT,
        "Arms not straight at the top",
        "Elbows clearly bent before going down",
        False,
    ),
    Choice("0", UNCLEAR, "Can't tell", "Hidden, blurred, or not a full push-up", True),
)
FAULTS: tuple[str, ...] = tuple(c.value for c in CHOICES if not c.alone)


# --------------------------------------------------------------------------- rep list


@dataclass(frozen=True)
class LabelRep:
    """One rep to label. Frame numbers count from 0 in the source video, both ends included."""

    rep_id: str
    source: str  # video path relative to the dataset folder
    subject: str  # "s07"
    start: int
    end: int
    fps: float
    x0: int  # part of the picture to show (pixels)
    y0: int
    x1: int
    y1: int


def _crop(vk: VideoKeypoints, start: int, end: int, margin: float) -> tuple[int, int, int, int]:
    """Box around the athlete during the rep, with ``margin`` (a fraction of their size) around."""
    points = vk.keypoints[start : end + 1].reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return 0, 0, vk.width, vk.height
    # Percentiles: a single badly placed joint must not zoom the picture out.
    low, high = np.percentile(points, 1, axis=0), np.percentile(points, 99, axis=0)
    pad = margin * float(max(high - low))
    return (
        max(0, int(low[0] - pad)),
        max(0, int(low[1] - pad)),
        min(vk.width, int(high[0] + pad) + 1),
        min(vk.height, int(high[1] + pad) + 1),
    )


def build_rep_list(
    videos: Sequence[MendeleyVideo],
    ds: DatasetsConfig,
    fg: FormGuardConfig,
    get_estimator: Callable[[], PoseEstimator],
    progress: Callable[[str], None] = lambda _: None,
) -> list[LabelRep]:
    """Cut every video into reps and number them in a random (but repeatable) order."""
    cfg = ds.labelling
    cache = ds.paths.resolve("keypoints") / DATASET / Path(cfg.model).stem
    found: list[LabelRep] = []
    for n, video in enumerate(sorted(videos, key=lambda v: v.source), 1):
        progress(f"[{n}/{len(videos)}] {video.path.name}")
        vk = cached_video_keypoints(video.path, cache / f"{video.source}.npz", get_estimator, fg)
        height = shoulder_height(
            vk.keypoints,
            vk.confidence,
            vk.fps,
            fg.pose.kpt_conf,
            fg.pushup.min_trunk_lean_deg,
            cfg.cut,
        )
        for span in cut_pushups(height, vk.fps, cfg.cut):
            box = _crop(vk, span.start, span.end, cfg.clip_margin)
            found.append(
                LabelRep("", video.source, video.subject, span.start, span.end, vk.fps, *box)
            )
    random.Random(cfg.seed).shuffle(found)
    return [LabelRep(f"r{n:03d}", *astuple(rep)[1:]) for n, rep in enumerate(found, 1)]


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write the whole file or nothing, so a crash can never leave half of the labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(partial, path)


def save_rep_list(path: Path, reps: Sequence[LabelRep]) -> None:
    _write_csv(path, [f.name for f in fields(LabelRep)], [astuple(r) for r in reps])


def load_rep_list(path: Path) -> list[LabelRep]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            LabelRep(
                rep_id=row["rep_id"],
                source=row["source"],
                subject=row["subject"],
                start=int(row["start"]),
                end=int(row["end"]),
                fps=float(row["fps"]),
                x0=int(row["x0"]),
                y0=int(row["y0"]),
                x1=int(row["x1"]),
                y1=int(row["y1"]),
            )
            for row in csv.DictReader(fh)
        ]


# --------------------------------------------------------------------------- video


def read_clip(raw_dir: Path, rep: LabelRep, cfg: LabellingConfig) -> list[bytes]:
    """The rep's frames as JPEG images, cropped to the athlete."""
    pad = round(cfg.clip_pad_s * rep.fps)
    first, last = max(0, rep.start - pad), rep.end + pad
    capture = cv2.VideoCapture(str(raw_dir / rep.source))
    frames: list[bytes] = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for _ in range(first, last + 1):
            ok, frame = capture.read()
            if not ok:
                break  # the padding may run past the end of the video
            view = frame[rep.y0 : rep.y1, rep.x0 : rep.x1]
            scale = cfg.clip_max_width / view.shape[1]
            if scale < 1.0:
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            encoded, data = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if encoded:
                frames.append(data.tobytes())
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames could be read from {raw_dir / rep.source}")
    return frames


# --------------------------------------------------------------------------- labels


def check_labels(values: Iterable[str]) -> tuple[str, ...]:
    """Valid labels in a fixed order; ValueError for anything the page should never send."""
    chosen = set(values)
    unknown = chosen - {c.value for c in CHOICES}
    if unknown:
        raise ValueError(f"unknown label(s): {sorted(unknown)}")
    if not chosen:
        raise ValueError("no label given")
    if len(chosen) > 1 and any(c.value in chosen for c in CHOICES if c.alone):
        raise ValueError("'correct' and 'unclear' cannot be combined with another label")
    return tuple(c.value for c in CHOICES if c.value in chosen)


def labels_path(folder: Path, name: str) -> Path:
    if not NAME_RE.fullmatch(name):
        raise ValueError("the name may only contain a-z, 0-9, - and _ (at most 20 characters)")
    return folder / f"labels_{name}.csv"


class LabelStore:
    """One person's labels, saved to disk after every answer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._labels: dict[str, tuple[str, ...]] = {}
        if path.exists():
            with path.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self._labels[row["rep_id"]] = check_labels(row["labels"].split(SEPARATOR))

    @property
    def labels(self) -> dict[str, tuple[str, ...]]:
        with self._lock:
            return dict(self._labels)

    def set(self, rep_id: str, values: Iterable[str]) -> tuple[str, ...]:
        labels = check_labels(values)
        with self._lock:
            updated = {**self._labels, rep_id: labels}
            rows = [(k, SEPARATOR.join(v)) for k, v in sorted(updated.items())]
            _write_csv(self.path, ("rep_id", "labels"), rows)
            self._labels = updated
        return labels


# --------------------------------------------------------------------------- summary


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Agreement beyond chance: 1 = perfect, 0 = chance. NaN if both always gave one answer."""
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty sequences of the same length")
    x, y = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = float(np.mean(x == y))
    expected = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else float("nan")


def summary(reps: Sequence[LabelRep], people: Mapping[str, Mapping[str, tuple[str, ...]]]) -> str:
    """Label counts per labeller and, for every pair of labellers, how often they agree."""
    subject = {r.rep_id: r.subject for r in reps}
    lines: list[str] = []
    for name, labels in people.items():
        known = {k: v for k, v in labels.items() if k in subject}
        lines.append(f"{name}: {len(known)} of {len(reps)} reps labelled")
        for choice in CHOICES:
            hits = [k for k, v in known.items() if choice.value in v]
            count = len({subject[k] for k in hits})
            lines.append(f"  {choice.title:30}{len(hits):4} reps  {count:3} people")
    names = list(people)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            lines += _agreement(first, people[first], second, people[second])
    return "\n".join(lines)


def _agreement(
    name_a: str,
    a: Mapping[str, tuple[str, ...]],
    name_b: str,
    b: Mapping[str, tuple[str, ...]],
) -> list[str]:
    both = sorted(set(a) & set(b))
    clear = [k for k in both if UNCLEAR not in a[k] and UNCLEAR not in b[k]]
    lines = [f"{name_a} and {name_b}: {len(both)} reps in common, {len(clear)} clear to both"]
    if not clear:
        return lines
    same = sum(a[k] == b[k] for k in clear) / len(clear)
    lines.append(f"  exactly the same answer: {same:.0%}")
    for value in (FormLabel.CORRECT.value, *FAULTS):
        x, y = [value in a[k] for k in clear], [value in b[k] for k in clear]
        title = next(c.title for c in CHOICES if c.value == value)
        if not any(x) and not any(y):
            lines.append(f"  {title:30}never used")
            continue
        agree = sum(p == q for p, q in zip(x, y, strict=True)) / len(clear)
        kappa = round(cohen_kappa(x, y), 2) + 0.0  # + 0.0 turns "-0.0" into "0.0"
        lines.append(f"  {title:30}{agree:4.0%} agree, kappa {kappa:.2f}")
    return lines
