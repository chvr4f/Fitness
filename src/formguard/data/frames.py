"""Sample still frames from videos (for labelling pose test sets)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from formguard.video import VideoFileSource

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")


def find_videos(inputs: list[Path]) -> list[Path]:
    """Expand files and folders (recursively) into a sorted list of video files."""
    videos: set[Path] = set()
    for item in inputs:
        if item.is_dir():
            videos.update(p for p in item.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
        elif item.suffix.lower() in VIDEO_EXTENSIONS:
            videos.add(item)
    return sorted(videos)


def extract_frames(
    video: Path,
    out_dir: Path,
    every_s: float = 1.0,
    max_frames: int = 0,
    max_side: int = 0,
) -> list[Path]:
    """Save one JPEG every ``every_s`` seconds to ``out_dir/<video stem>_<frame>.jpg``.

    ``max_frames`` caps frames per video (0 = no cap); ``max_side`` downsizes so the longer
    side is at most this many pixels (0 = keep the original size).
    """
    source = VideoFileSource(str(video))
    step = max(1, round(every_s * source.fps))
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    index = 0
    try:
        while not max_frames or len(written) < max_frames:
            ok, frame, _ = source.read()
            if not ok or frame is None:
                break
            if index % step == 0:
                if max_side and max(frame.shape[:2]) > max_side:
                    scale = max_side / max(frame.shape[:2])
                    frame = np.asarray(
                        cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        dtype=np.uint8,
                    )
                path = out_dir / f"{video.stem}_{index:06d}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                written.append(path)
            index += 1
    finally:
        source.release()
    return written
