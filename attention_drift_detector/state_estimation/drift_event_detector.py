from __future__ import annotations

from ..common.enums import AttentionState
from ..common.types import AttentionEvent


class DriftEventDetector:
    """
    Detect sustained drift events. With `now_s` the length is measured in seconds,
    without it in consecutive frames.
    """

    def __init__(self, drift_seconds_threshold: float, fps: int) -> None:
        self._threshold_s = drift_seconds_threshold
        self._threshold_frames = max(1, int(drift_seconds_threshold * max(1, fps)))
        self._consecutive_drifting = 0
        self._started_s: float | None = None
        self._active_event = False

    def rearm(self) -> None:
        """The reminder could not be sent. Report the same drift again at the next update."""
        self._active_event = False

    def update(self, event: AttentionEvent, now_s: float | None = None) -> bool:
        if event.state == AttentionState.DRIFTING:
            self._consecutive_drifting += 1
            if self._started_s is None:
                self._started_s = now_s
        else:
            self._consecutive_drifting = 0
            self._started_s = None
            self._active_event = False
            return False

        if now_s is None or self._started_s is None:
            long_enough = self._consecutive_drifting >= self._threshold_frames
        else:
            long_enough = now_s - self._started_s >= self._threshold_s
        if long_enough and not self._active_event:
            self._active_event = True
            return True
        return False

