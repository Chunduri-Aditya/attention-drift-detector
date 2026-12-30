from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Google's MediaPipe Face Landmarker model (Apache 2.0). OpenCV runs it directly:
# the mediapipe package from 0.10.35 on contains a usage reporter to Google with no
# documented off switch, and this tool promises that nothing leaves the machine.
_MODEL_PATH = Path(__file__).with_name("face_landmarker.task")
_MIN_CONFIDENCE = 0.7
_DETECTOR_SIZE = 128
_LANDMARK_SIZE = 256
_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263


@dataclass(slots=True)
class FaceMeshResult:
    landmarks_px: np.ndarray | None
    face_visibility: float
    image_size: tuple[int, int]


def _load_net(zipped: zipfile.ZipFile, name: str) -> cv2.dnn.Net:
    return cv2.dnn.readNetFromTFLite(np.frombuffer(zipped.read(name), dtype=np.uint8))


def _anchor_centres() -> np.ndarray:
    """Grid points the detector measures from: 2 per cell on 16x16, then 6 per cell on 8x8."""
    centres = [
        ((x + 0.5) / cells, (y + 0.5) / cells)
        for cells, per_cell in ((16, 2), (8, 6))
        for y in range(cells)
        for x in range(cells)
        for _ in range(per_cell)
    ]
    return np.array(centres, dtype=np.float32) * _DETECTOR_SIZE


def _probability(score: float) -> float:
    return float(1 / (1 + np.exp(-np.clip(score, -100, 100))))


def _square_around(points: np.ndarray, left_eye: np.ndarray, right_eye: np.ndarray) -> np.ndarray:
    """Top left, top right and bottom left corner of a square 1.5 times the face, level with the eyes."""
    dx, dy = right_eye - left_eye
    along = np.array([dx, dy]) / max(1e-6, float(np.hypot(dx, dy)))
    axes = np.array([along, [-along[1], along[0]]])
    turned = points @ axes.T
    low, high = turned.min(axis=0), turned.max(axis=0)
    centre = (low + high) / 2 @ axes
    half = 1.5 * float((high - low).max()) / 2 * axes
    return np.array([centre - half[0] - half[1], centre + half[0] - half[1], centre - half[0] + half[1]])


class FaceMeshExtractor:
    """
    Face landmarks for the first face, as 478 points in pixels.

    A small network finds the face, a second one places the points. While the
    points are good, the next frame starts from them instead of searching again.
    """

    def __init__(self) -> None:
        with zipfile.ZipFile(_MODEL_PATH) as zipped:
            self._detector = _load_net(zipped, "face_detector.tflite")
            self._landmarker = _load_net(zipped, "face_landmarks_detector.tflite")
        self._anchors = _anchor_centres()
        self._square: np.ndarray | None = None  # where the face was in the last frame

    def _find_face(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        scale = _DETECTOR_SIZE / max(h, w)
        shift = (_DETECTOR_SIZE - scale * w) / 2, (_DETECTOR_SIZE - scale * h) / 2
        small = cv2.warpAffine(
            frame_bgr, np.array([[scale, 0, shift[0]], [0, scale, shift[1]]]), (_DETECTOR_SIZE, _DETECTOR_SIZE)
        )
        self._detector.setInput(cv2.dnn.blobFromImage(small, 1 / 127.5, mean=(127.5,) * 3, swapRB=True))
        scores, boxes = self._detector.forward(("classificators", "regressors"))
        best = int(scores[0, :, 0].argmax())
        if _probability(scores[0, best, 0]) < _MIN_CONFIDENCE:
            return None
        # Centre, size, then six key points. The first two key points are the eyes.
        values = boxes[0, best].reshape(-1, 2)
        centre, size = values[0] + self._anchors[best], values[1]
        eyes = values[2:4] + self._anchors[best]
        corners = centre + size / 2 * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
        return _square_around((corners - shift) / scale, *((eyes - shift) / scale))

    def _place_points(self, frame_bgr: np.ndarray, square: np.ndarray) -> tuple[np.ndarray, bool]:
        """The 478 points, and whether the network is sure that this is a face."""
        n = _LANDMARK_SIZE
        to_frame = cv2.getAffineTransform(np.array([[0, 0], [n, 0], [0, n]], np.float32), square.astype(np.float32))
        crop = cv2.warpAffine(
            frame_bgr, to_frame, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        self._landmarker.setInput(cv2.dnn.blobFromImage(crop, 1 / 255.0, swapRB=True))
        points, score = self._landmarker.forward(("Identity", "Identity_1"))
        points = points.reshape(-1, 3)[:, :2] @ to_frame[:, :2].T + to_frame[:, 2]
        return points, _probability(score.ravel()[0]) >= _MIN_CONFIDENCE

    @staticmethod
    def _next_square(points: np.ndarray) -> np.ndarray:
        return _square_around(points, points[_LEFT_EYE_OUTER], points[_RIGHT_EYE_OUTER])

    def extract(self, frame_bgr: np.ndarray) -> FaceMeshResult:
        h, w = frame_bgr.shape[:2]
        points, sure = None, False
        if self._square is not None:
            points, sure = self._place_points(frame_bgr, self._square)
        if not sure:
            square = self._find_face(frame_bgr)
            if square is not None:
                # The first crop is rough, so place the points twice and judge the second try.
                points, _ = self._place_points(frame_bgr, square)
                points, sure = self._place_points(frame_bgr, self._next_square(points))
        if not sure:
            self._square = None
            return FaceMeshResult(landmarks_px=None, face_visibility=0.0, image_size=(w, h))

        self._square = self._next_square(points)
        return FaceMeshResult(landmarks_px=points.astype(np.float32), face_visibility=1.0, image_size=(w, h))

    def close(self) -> None:
        self._square = None
