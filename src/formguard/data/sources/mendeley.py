"""Mendeley 10.17632/kgbb3yn47p.3 "Multi-View Raw Video Dataset of Seven Fitness Exercises".

Gym MP4s of 26 subjects, labelled good/bad per video, filmed front / side / diagonal. The file
naming encodes subject, exercise, quality and view; the parser reads those from any folder or
file-name token, so any of the three zip layouts (exercise-, quality- or subject-wise) works.
Videos are run through the pose model once (cached), cut into reps, and each rep becomes a
sample labelled ``correct`` (good) or ``incorrect`` (bad, error type unknown).

Some files are byte-identical copies of each other. Copies filed under another person are listed
in the config (``misfiled``) and skipped. A video labelled both good and bad is kept once with
quality ``unknown``: it can be labelled by hand, but is never used with the dataset's own label.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from formguard.config import FormGuardConfig
from formguard.data.config import DatasetsConfig, MendeleyConfig
from formguard.data.samples import Sample, resample_sequence
from formguard.data.segment import segment_reps, sequence_features
from formguard.data.sources import Report
from formguard.data.video_keypoints import cached_video_keypoints
from formguard.features import View
from formguard.pose import PoseEstimator

DATASET = "mendeley"
UNKNOWN = "unknown"  # quality of a video that the dataset labels both good and bad

QUALITY_TOKENS = {
    "good": "good",
    "correct": "good",
    "proper": "good",
    "bad": "bad",
    "incorrect": "bad",
    "wrong": "bad",
    "improper": "bad",
}
VIEW_TOKENS = {
    "front": "front",
    "frontal": "front",
    "side": "side",
    "lateral": "side",
    "diagonal": "diagonal",
    "diag": "diagonal",
    "oblique": "diagonal",
}
SUBJECT_RE = re.compile(
    r"(?<![a-z])(?:subject|subj|sub|participant|person|s|p)[ _-]*0*(\d{1,3})(?![\d])"
)


@dataclass(frozen=True)
class MendeleyVideo:
    path: Path
    source: str  # path relative to the raw folder
    subject: str  # "s07"
    quality: str  # "good" / "bad" / "unknown" (the dataset says both)
    view: str  # "front" / "side" / "diagonal"


def parse_video_path(relative: str) -> tuple[str, str, str]:
    """``(subject, quality, view)`` from a path; raises ValueError explaining what is missing."""
    lower = relative.lower()
    tokens = re.split(r"[^a-z0-9]+", lower)
    qualities = {QUALITY_TOKENS[t] for t in tokens if t in QUALITY_TOKENS}
    views = {VIEW_TOKENS[t] for t in tokens if t in VIEW_TOKENS}
    subjects = {int(m) for m in SUBJECT_RE.findall(lower)}
    problems = []
    if len(qualities) != 1:
        problems.append(f"quality {sorted(qualities) or 'not found'}")
    if len(views) != 1:
        problems.append(f"view {sorted(views) or 'not found'}")
    if len(subjects) != 1:
        problems.append(f"subject {sorted(subjects) or 'not found'}")
    if problems:
        raise ValueError("cannot parse " + ", ".join(problems))
    return f"s{subjects.pop():02d}", qualities.pop(), views.pop()


def _drop_copies(videos: list[MendeleyVideo], report: Report) -> list[MendeleyVideo]:
    """Keep one of each set of byte-identical files (only files of equal size are compared)."""
    by_size: dict[int, list[MendeleyVideo]] = {}
    for video in videos:
        by_size.setdefault(video.path.stat().st_size, []).append(video)
    by_content: dict[str, list[MendeleyVideo]] = {}
    for size, group in by_size.items():
        for video in group:
            same = hashlib.sha256(video.path.read_bytes()).hexdigest() if len(group) > 1 else ""
            by_content.setdefault(f"{size}:{same}", []).append(video)

    kept: dict[Path, MendeleyVideo] = {}
    for copies in by_content.values():
        first = copies[0]
        if len({v.subject for v in copies}) > 1:
            names = ", ".join(v.path.name for v in copies)
            report.problem(f"same video under several people, list the wrong one: {names}")
        if len({v.quality for v in copies}) > 1:
            report.notes.append(f"{first.path.name}: labelled both good and bad")
            first = dataclasses.replace(first, quality=UNKNOWN)
        kept[first.path] = first
    return [kept[v.path] for v in videos if v.path in kept]


def discover(raw_dir: Path, cfg: MendeleyConfig) -> tuple[list[MendeleyVideo], Report]:
    report = Report(DATASET)
    extensions = {e.lower() for e in cfg.video_extensions}
    seen: set[tuple[str, int]] = set()
    videos: list[MendeleyVideo] = []
    duplicates = misfiled = 0
    for path in sorted(raw_dir.rglob("*")):
        if path.suffix.lower() not in extensions or path.name.startswith("._"):
            continue
        relative = path.relative_to(raw_dir).as_posix()
        if cfg.exercise_keyword not in relative.lower():
            continue  # another exercise
        if path.stem in cfg.misfiled:
            misfiled += 1
            continue
        key = (path.name.lower(), path.stat().st_size)
        if key in seen:
            duplicates += 1  # same video extracted from more than one zip layout
            continue
        seen.add(key)
        try:
            subject, quality, view = parse_video_path(relative)
        except ValueError as exc:
            report.problem(f"{relative}: {exc}")
            continue
        videos.append(MendeleyVideo(path, relative, subject, quality, view))
    videos = _drop_copies(videos, report)
    report.found = len(videos)
    if misfiled:
        report.notes.append(f"{misfiled} copies of another person's video skipped")
    if duplicates:
        report.notes.append(f"{duplicates} duplicate videos ignored (several zip layouts)")
    subjects = {v.subject for v in videos}
    report.notes.append(
        f"{len(subjects)} subjects; views "
        + ", ".join(
            f"{v}={sum(x.view == v for x in videos)}" for v in ("front", "side", "diagonal")
        )
    )
    return videos, report


def _view(name: str) -> View | None:
    return {"side": View.SIDE, "front": View.FRONT}.get(name)  # diagonal: average both sides


def convert(
    videos: list[MendeleyVideo],
    ds: DatasetsConfig,
    fg: FormGuardConfig,
    get_estimator: Callable[[], PoseEstimator],
    model_name: str,
    report: Report,
    progress: Callable[[str], None] = lambda _: None,
) -> list[Sample]:
    cfg = ds.mendeley
    cache_root = ds.paths.resolve("keypoints") / DATASET / model_name
    samples: list[Sample] = []
    for n, video in enumerate(videos, 1):
        if video.quality == UNKNOWN:
            continue
        progress(f"[{n}/{len(videos)}] {video.source}")
        vk = cached_video_keypoints(
            video.path, cache_root / f"{video.source}.npz", get_estimator, fg
        )
        features = sequence_features(
            vk.keypoints, vk.confidence, vk.t, _view(video.view), fg.pose.kpt_conf
        )
        spans = segment_reps(features, fg.squat.reps, fg.squat.calibration)
        if not spans:
            report.problem(f"{video.source}: no complete rep found")
        for rep_index, span in enumerate(spans, 1):
            if span.length < ds.sequences.min_source_frames:
                continue
            sl = slice(span.start, span.end + 1)
            kp = vk.keypoints[sl] / vk.height  # pixels -> image-height units
            vis = np.where(np.all(np.isfinite(kp), axis=-1), vk.confidence[sl], 0.0)
            kp_r, vis_r = resample_sequence(kp, vis, ds.sequences.frames)
            samples.append(
                Sample(
                    keypoints=kp_r,
                    visibility=vis_r,
                    label=cfg.labels[video.quality],
                    dataset=DATASET,
                    subject_id=f"{DATASET}:{video.subject}",
                    view=video.view,
                    source=video.source,
                    rep_index=rep_index,
                    fps=vk.fps,
                    source_frames=span.length,
                )
            )
    report.used = len(samples)
    return samples
