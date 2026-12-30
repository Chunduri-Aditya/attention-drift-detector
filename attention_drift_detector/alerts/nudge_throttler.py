from __future__ import annotations

import time


class NudgeThrottler:
    """`now_s` is the caller's clock in seconds. Without it the computer's own clock counts."""

    def __init__(self, cooldown_s: float, max_consecutive_nudges: int) -> None:
        self._cooldown_s = cooldown_s
        self._max_consecutive_nudges = max_consecutive_nudges
        self._last_nudge_ts = float("-inf")  # no nudge yet
        self._nudges_since_recovery = 0

    def mark_recovery(self) -> None:
        self._nudges_since_recovery = 0

    def can_nudge(self, now_s: float | None = None) -> tuple[bool, float]:
        now = time.monotonic() if now_s is None else now_s
        elapsed = now - self._last_nudge_ts
        if elapsed < self._cooldown_s:
            return False, self._cooldown_s - elapsed
        return True, 0.0

    def mark_nudged(self, now_s: float | None = None) -> bool:
        """
        Returns True when break suggestion should be shown.
        """
        self._last_nudge_ts = time.monotonic() if now_s is None else now_s
        self._nudges_since_recovery += 1
        return self._nudges_since_recovery >= self._max_consecutive_nudges

