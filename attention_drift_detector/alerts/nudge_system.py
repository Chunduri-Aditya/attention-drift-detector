from __future__ import annotations

from datetime import datetime

from ..common.types import DriftAlert
from .notifier import send_break_suggestion, send_nudge
from .nudge_throttler import NudgeThrottler


class NudgeSystem:
    def __init__(self, throttler: NudgeThrottler, silent: bool = False) -> None:
        self._throttler = throttler
        self._silent = silent  # count reminders, but do not send them

    def on_recovery(self) -> None:
        self._throttler.mark_recovery()

    def maybe_nudge(self, session_id: str, now_s: float | None = None) -> tuple[DriftAlert | None, bool]:
        allowed, cooldown_remaining = self._throttler.can_nudge(now_s)
        if not allowed:
            return None, False

        should_suggest_break = self._throttler.mark_nudged(now_s)

        if self._silent:
            pass
        elif should_suggest_break:
            send_break_suggestion()
        else:
            send_nudge()

        alert = DriftAlert(
            timestamp=datetime.utcnow(),
            session_id=session_id,
            reason="sustained_drift",
            cooldown_remaining_s=cooldown_remaining,
        )
        return alert, should_suggest_break

