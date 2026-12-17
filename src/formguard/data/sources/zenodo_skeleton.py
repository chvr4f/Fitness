"""Zenodo 18859797 "Non-standard Squat Posture Detection Method Using Human Skeleton".

MediaPipe-33 landmark CSVs, one squat rep per clip, named ``p01_Standard_01.csv`` (subject,
class, trial) in class folders. Columns: ``Frame, x_0, y_0, z_0, v_0, ..., x_32, y_32, z_32, v_32``
with x/y normalised by image width/height. The zips may be kept zipped or extracted;
``02_Err_GoodMorning.zip`` alone already contains all three classes.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from formguard.config import FormGuardConfig
from formguard.data.config import DatasetsConfig, ZenodoSkeletonConfig
from formguard.data.keypoint_maps import MEDIAPIPE33_TO_COCO17, remap
from formguard.data.samples import Sample, resample_sequence
from formguard.data.segment import RepSpan, detect_view, segment_reps, sequence_features
from formguard.data.sources import Report

FloatArray = NDArray[np.float64]

DATASET = "zenodo_skeleton"
CLIP_RE = re.compile(r"^(?P<subject>p\d+)_(?P<cls>[A-Za-z]+)_(?P<trial>\d+)\.csv$")
MEDIAPIPE_LANDMARKS = 33


@dataclass(frozen=True)
class SkeletonClip:
    name: str  # path inside the raw folder or zip, e.g. "00_Standard/p01_Standard_01.csv"
    subject: str  # "p01"
    class_token: str  # lower case: "standard", "shallow", "gm"
    trial: int
    read: Callable[[], str]


def _csv_sources(raw_dir: Path) -> list[tuple[str, Callable[[], str]]]:
    sources: list[tuple[str, Callable[[], str]]] = []
    for path in sorted(raw_dir.rglob("*.csv")):
        sources.append((path.relative_to(raw_dir).as_posix(), path.read_text))
    for zpath in sorted(raw_dir.rglob("*.zip")):
        archive = zipfile.ZipFile(zpath)
        for name in archive.namelist():
            if name.endswith(".csv") and not name.startswith("__MACOSX"):

                def read(archive: zipfile.ZipFile = archive, name: str = name) -> str:
                    return archive.read(name).decode("utf-8")

                sources.append((name, read))
    return sources


def discover(raw_dir: Path, cfg: ZenodoSkeletonConfig) -> tuple[list[SkeletonClip], Report]:
    report = Report(DATASET)
    clips: dict[str, SkeletonClip] = {}
    duplicates = 0
    for name, read in _csv_sources(raw_dir):
        base = name.rsplit("/", 1)[-1]
        match = CLIP_RE.match(base)
        if not match:
            report.problem(f"{name}: file name is not <subject>_<class>_<trial>.csv")
            continue
        token = match["cls"].lower()
        if token not in cfg.labels:
            report.problem(f"{name}: unknown class '{match['cls']}' (see zenodo_skeleton.labels)")
            continue
        if base in clips:
            duplicates += 1  # the same clip in several zips / also extracted
            continue
        clips[base] = SkeletonClip(name, match["subject"].lower(), token, int(match["trial"]), read)
    report.found = len(clips)
    if duplicates:
        report.notes.append(f"{duplicates} duplicate clips ignored (same file in several zips)")
    return sorted(clips.values(), key=lambda c: c.name), report


def parse_clip_csv(text: str) -> tuple[FloatArray, FloatArray]:
    """Landmarks ``(T, 33, 2)`` (normalised x, y) and visibility ``(T, 33)``."""
    header, _, body = text.partition("\n")
    columns = header.strip().split(",")
    expected = 1 + 4 * MEDIAPIPE_LANDMARKS
    if len(columns) != expected or columns[0].lower() != "frame":
        raise ValueError(f"unexpected header with {len(columns)} columns")
    values = np.loadtxt(io.StringIO(body), delimiter=",", ndmin=2)
    if values.shape[1] != expected:
        raise ValueError(f"rows have {values.shape[1]} values, expected {expected}")
    per_landmark = values[:, 1:].reshape(len(values), MEDIAPIPE_LANDMARKS, 4)
    return per_landmark[..., :2], per_landmark[..., 3]


def _pick_span(spans: list[RepSpan], hip_rel: FloatArray, n_frames: int) -> tuple[RepSpan, str]:
    if len(spans) == 1:
        return spans[0], "ok"
    if not spans:
        return RepSpan(0, n_frames - 1), "whole_clip"

    def depth(span: RepSpan) -> float:
        window = hip_rel[span.start : span.end + 1]
        finite = window[np.isfinite(window)]
        return float(finite.min()) if finite.size else np.inf

    return min(spans, key=depth), "deepest_of_several"


def convert(
    clips: list[SkeletonClip], ds: DatasetsConfig, fg: FormGuardConfig, report: Report
) -> list[Sample]:
    cfg = ds.zenodo_skeleton
    samples: list[Sample] = []
    outcomes: dict[str, int] = {}
    for clip in clips:
        try:
            landmarks, vis33 = parse_clip_csv(clip.read())
        except ValueError as exc:
            report.problem(f"{clip.name}: {exc}")
            continue
        keypoints, visibility = remap(landmarks, vis33, MEDIAPIPE33_TO_COCO17)
        keypoints[..., 0] *= cfg.aspect_ratio  # x/width -> x/height: same unit as y
        keypoints[visibility < cfg.min_visibility] = np.nan
        t = np.arange(len(keypoints)) / cfg.fps

        features = sequence_features(keypoints, visibility, t, None, cfg.min_visibility)
        spans = segment_reps(features, fg.squat.reps, fg.squat.calibration)
        hip_rel = np.array([f.hip_rel for f in features])
        span, outcome = _pick_span(spans, hip_rel, len(keypoints))
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if span.length < ds.sequences.min_source_frames:
            report.problem(f"{clip.name}: rep too short ({span.length} frames)")
            continue
        sl = slice(span.start, span.end + 1)
        kp, vis = resample_sequence(keypoints[sl], visibility[sl], ds.sequences.frames)
        samples.append(
            Sample(
                keypoints=kp,
                visibility=vis,
                label=cfg.labels[clip.class_token],
                dataset=DATASET,
                subject_id=f"zenodo:{clip.subject}",
                view=detect_view(keypoints, fg.view.side_max_ratio, fg.view.front_min_ratio),
                source=clip.name,
                rep_index=1,
                fps=cfg.fps,
                source_frames=span.length,
            )
        )
    report.used = len(samples)
    report.notes.append(
        "rep cutting: "
        + ", ".join(f"{k}={v}" for k, v in sorted(outcomes.items()))
        + " (whole_clip = no rep found by the state machine, whole clip used)"
    )
    report.notes.append(
        f"aspect ratio {cfg.aspect_ratio:.3f} assumed (not published): affects angles and view, "
        "not hip_rel"
    )
    return samples
