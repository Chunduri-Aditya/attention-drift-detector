from __future__ import annotations

import numpy as np


class GazeEstimator:
    """
    Lightweight iris-based gaze proxy.
    Produces an approximate unit vector in camera space: how far each iris sits from
    the middle of its own eye, as a share of that eye's width, averaged over both eyes.
    """

    _LEFT_IRIS_CENTER = 468
    _RIGHT_IRIS_CENTER = 473
    _LEFT_EYE_OUTER = 33
    _RIGHT_EYE_OUTER = 263
    _LEFT_EYE_INNER = 133
    _RIGHT_EYE_INNER = 362

    def estimate(self, landmarks_px: np.ndarray, image_size: tuple[int, int]) -> tuple[float, float, float]:
        offsets = []
        for iris, outer, inner in (
            (self._LEFT_IRIS_CENTER, self._LEFT_EYE_OUTER, self._LEFT_EYE_INNER),
            (self._RIGHT_IRIS_CENTER, self._RIGHT_EYE_OUTER, self._RIGHT_EYE_INNER),
        ):
            corners = landmarks_px[outer], landmarks_px[inner]
            eye_width = max(1.0, float(np.linalg.norm(corners[0] - corners[1])))
            offsets.append((landmarks_px[iris] - (corners[0] + corners[1]) * 0.5) / eye_width)
        dx, dy = np.mean(offsets, axis=0)
        gaze = np.array([dx, dy, 1.0], dtype=np.float32)
        norm = float(np.linalg.norm(gaze))
        if norm == 0.0:
            return 0.0, 0.0, 1.0
        gaze /= norm
        return float(gaze[0]), float(gaze[1]), float(gaze[2])

