from __future__ import annotations

import time
from collections.abc import Iterator

import cv2
import numpy as np


class WebcamCapture:
    """
    OpenCV camera wrapper that yields in-memory frames only.
    With `video_path` it plays a recorded clip at normal speed instead of the camera,
    or as fast as this computer can with `wait=False`.
    """

    def __init__(
        self, camera_index: int = 0, width: int = 1280, height: int = 720, video_path: str | None = None, wait: bool = True
    ) -> None:
        self.wait = wait
        self.camera_index = camera_index
        self.video_path = video_path
        self.width = width
        self.height = height
        self._capture: cv2.VideoCapture | None = None

    @property
    def fps(self) -> float:
        """Pictures per second that the source says it has, or 30 when it does not say."""
        if self._capture is None:
            raise RuntimeError("WebcamCapture must be entered before reading its picture rate.")
        return self._capture.get(cv2.CAP_PROP_FPS) or 30.0

    def __enter__(self) -> "WebcamCapture":
        if self.video_path is not None:
            self._capture = cv2.VideoCapture(self.video_path)
            if not self._capture.isOpened():
                raise RuntimeError(f"Could not open the video file: {self.video_path}")
            return self

        self._capture = cv2.VideoCapture(self.camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        if not self._capture.isOpened():
            raise RuntimeError(
                "Could not open the camera. On a Mac, allow it for your terminal under "
                "System Settings, Privacy and Security, Camera, then try again."
            )
        return self

    def __exit__(self, *_: object) -> None:
        self.release()

    def frames(self) -> Iterator[np.ndarray]:
        if self._capture is None:
            raise RuntimeError("WebcamCapture must be entered before reading frames.")

        frame_s = 1.0 / self.fps
        due = time.monotonic()
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break
            if self.video_path is not None and self.wait:
                due += frame_s
                time.sleep(max(0.0, due - time.monotonic()))
            yield frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

