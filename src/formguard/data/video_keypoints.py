"""Run the pose model over a whole video once and cache the keypoints (the slow step)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from formguard.config import FormGuardConfig
from formguard.features import KeypointSmoother
from formguard.keypoints import NUM_KEYPOINTS
from formguard.pose import MainPersonTracker, PoseEstimator
from formguard.video import VideoFileSource

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class VideoKeypoints:
    """Main person's smoothed keypoints for every frame of a video."""

    keypoints: FloatArray  # (T, 17, 2) pixels, NaN = missing
    confidence: FloatArray  # (T, 17), 0 when nobody was detected
    t: FloatArray  # (T,) seconds
    width: int
    height: int
    fps: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            keypoints=self.keypoints,
            confidence=self.confidence,
            t=self.t,
            meta=np.array([self.width, self.height, self.fps], dtype=np.float64),
        )

    @classmethod
    def load(cls, path: Path) -> VideoKeypoints:
        with np.load(path, allow_pickle=False) as data:
            width, height, fps = data["meta"]
            return cls(
                keypoints=data["keypoints"],
                confidence=data["confidence"],
                t=data["t"],
                width=int(width),
                height=int(height),
                fps=float(fps),
            )


def extract_video_keypoints(
    video: Path, estimator: PoseEstimator, cfg: FormGuardConfig, max_frames: int = 0
) -> VideoKeypoints:
    """Pose on every frame, with the live demo's person tracking and smoothing."""
    source = VideoFileSource(str(video))
    tracker = MainPersonTracker(cfg.pose.keep_target_iou, cfg.pose.max_lost_frames)
    smoother = KeypointSmoother(cfg.smoothing, cfg.pose.kpt_conf)
    kps: list[FloatArray] = []
    confs: list[FloatArray] = []
    times: list[float] = []
    width = height = 0
    try:
        while not max_frames or len(times) < max_frames:
            ok, frame, t = source.read()
            if not ok or frame is None:
                break
            height, width = frame.shape[:2]
            person, is_new = tracker.update(estimator.detect(frame))
            if person is None:
                smoother.update(np.full((NUM_KEYPOINTS, 2), np.nan), np.zeros(NUM_KEYPOINTS))
                kps.append(np.full((NUM_KEYPOINTS, 2), np.nan))
                confs.append(np.zeros(NUM_KEYPOINTS))
            else:
                if is_new:
                    smoother.reset()
                kps.append(smoother.update(person.keypoints, person.keypoint_conf))
                confs.append(person.keypoint_conf.copy())
            times.append(t)
    finally:
        source.release()
    if not times:
        raise RuntimeError(f"No frames could be read from {video}")
    return VideoKeypoints(
        keypoints=np.stack(kps),
        confidence=np.stack(confs),
        t=np.array(times),
        width=width,
        height=height,
        fps=source.fps,
    )


def cached_video_keypoints(
    video: Path,
    cache_path: Path,
    get_estimator: Callable[[], PoseEstimator],
    cfg: FormGuardConfig,
) -> VideoKeypoints:
    """Load keypoints from ``cache_path``, or extract them (creating the model lazily) and cache."""
    if cache_path.exists():
        return VideoKeypoints.load(cache_path)
    result = extract_video_keypoints(video, get_estimator(), cfg)
    result.save(cache_path)
    return result
