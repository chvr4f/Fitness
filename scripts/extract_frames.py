"""Sample still frames from videos, e.g. to label a gym pose test set in Roboflow or CVAT.

Examples::

    uv run python scripts/extract_frames.py data/raw/mendeley_fitness_videos --out data/frames
    uv run python scripts/extract_frames.py clip.mp4 --every 0.5 --max-per-video 20 --max-side 1280
"""

from __future__ import annotations

import argparse
from pathlib import Path

from formguard.data.frames import extract_frames, find_videos


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="video files or folders (recursive)")
    parser.add_argument("--out", type=Path, default=Path("data/frames"), help="output folder")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    parser.add_argument("--max-per-video", type=int, default=0, help="0 = no limit")
    parser.add_argument("--max-side", type=int, default=0, help="downsize longer side (0 = keep)")
    parser.add_argument("--keyword", default="", help="only videos whose path contains this")
    args = parser.parse_args()

    videos = [v for v in find_videos(args.inputs) if args.keyword.lower() in str(v).lower()]
    if not videos:
        raise SystemExit("No videos found.")
    total = 0
    for n, video in enumerate(videos, 1):
        written = extract_frames(
            video, args.out / video.stem, args.every, args.max_per_video, args.max_side
        )
        total += len(written)
        print(f"[{n}/{len(videos)}] {video.name}: {len(written)} frames")
    print(f"Done: {total} frames in {args.out}")


if __name__ == "__main__":
    main()
