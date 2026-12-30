from __future__ import annotations

from collections import deque

from ..common.enums import AttentionState
from ..common.types import AttentionEvent


class TemporalSmoother:
    """
    Sliding-window majority smoother over frame-level attention states.
    With `window_s` and `now_s` the window is that many seconds, else `window_size` frames.
    """

    def __init__(self, window_size: int, window_s: float | None = None) -> None:
        self._window_size = max(1, window_size)
        self._window_s = window_s
        self._states: deque[tuple[float | None, AttentionEvent]] = deque()

    def push(self, event: AttentionEvent, now_s: float | None = None) -> AttentionEvent:
        self._states.append((now_s, event))
        if now_s is None or self._window_s is None:
            while len(self._states) > self._window_size:
                self._states.popleft()
        else:
            while len(self._states) > 1 and now_s - self._states[0][0] >= self._window_s:
                self._states.popleft()
        counts = {
            AttentionState.FOCUSED: 0,
            AttentionState.DRIFTING: 0,
            AttentionState.ABSENT: 0,
        }
        total_confidence = 0.0
        for _, item in self._states:
            counts[item.state] += 1
            total_confidence += item.confidence

        smoothed_state = max(counts, key=counts.get)
        mean_confidence = total_confidence / float(len(self._states))
        return AttentionEvent(
            timestamp=event.timestamp,
            state=smoothed_state,
            confidence=mean_confidence,
        )

