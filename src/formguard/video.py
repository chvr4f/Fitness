"""Frame sources: a threaded webcam reader (always the newest frame) and video files."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from formguard.config import CameraConfig

Image = NDArray[np.uint8]


class FrameSource(Protocol):
    is_live: bool

    def read(self) -> tuple[bool, Image | None, float]:
        """Return ``(ok, frame, t)`` where ``t`` is the capture time in seconds."""
        ...

    def release(self) -> None: ...


def parse_source(source: str) -> int | str:
    """``"0"`` -> camera index 0, anything else is a video path or URL."""
    return int(source) if source.isdigit() else source


class CameraSource:
    """Reads a webcam on a background thread and always hands out the newest frame.

    Without this, frames queue up inside the driver whenever inference is slower than the
    camera, and the overlay lags behind the athlete.
    """

    is_live = True

    def __init__(self, index: int, cfg: CameraConfig, first_frame_timeout_s: float = 5.0) -> None:
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. On macOS, allow camera access for your "
                "terminal / VS Code in System Settings > Privacy & Security > Camera."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self._cond = threading.Condition()
        self._frame: Image | None = None
        self._frame_id = 0
        self._read_id = 0
        self._t = 0.0
        self._failed = False
        self._running = True
        self._t0 = time.perf_counter()
        self._timeout = first_frame_timeout_s
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            with self._cond:
                if not ok:
                    self._failed = True
                    self._cond.notify_all()
                    return
                self._frame = np.asarray(frame, dtype=np.uint8)
                self._frame_id += 1
                self._t = time.perf_counter() - self._t0
                self._cond.notify_all()

    def read(self) -> tuple[bool, Image | None, float]:
        with self._cond:
            got = self._cond.wait_for(
                lambda: self._frame_id != self._read_id or self._failed, timeout=self._timeout
            )
            if not got or self._frame is None or self._frame_id == self._read_id:
                return False, None, 0.0
            self._read_id = self._frame_id
            self._timeout = 2.0  # only the first frame may take long (camera start-up)
            return True, self._frame, self._t

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


class VideoFileSource:
    """Sequential video file reader; timestamps come from the file's frame rate."""

    is_live = False

    def __init__(self, path: str) -> None:
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video {path!r}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0
        self._index = 0

    def read(self) -> tuple[bool, Image | None, float]:
        ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        t = self._index / self.fps
        self._index += 1
        return True, np.asarray(frame, dtype=np.uint8), t

    def release(self) -> None:
        self._cap.release()


def open_source(source: str, cfg: CameraConfig) -> CameraSource | VideoFileSource:
    parsed = parse_source(source)
    if isinstance(parsed, int):
        return CameraSource(parsed, cfg)
    return VideoFileSource(parsed)


def list_cameras(
    max_index: int = 6, open_camera: Callable[[int], Any] = cv2.VideoCapture
) -> list[tuple[int, int, int]]:
    """``(index, width, height)`` of every camera that opens and delivers a frame.

    OpenCV gives no camera names, so this is how to find e.g. an iPhone used as a webcam
    (macOS Continuity Camera): it is usually the index that is not the built-in camera.
    """
    found: list[tuple[int, int, int]] = []
    for index in range(max_index):
        cap = open_camera(index)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                found.append((index, int(w), int(h)))
        finally:
            cap.release()
    return found
