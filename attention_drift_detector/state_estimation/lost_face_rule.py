from __future__ import annotations

from ..common.enums import AttentionState
from ..common.types import AttentionEvent


class LostFaceRule:
    """
    A phone in the lap tilts the head so far down that the face is lost. If the
    last pose seen was already past the downward limit, the label stays "drifting"
    for up to `hold_s` seconds, then becomes "absent". A face lost from any other
    pose is "absent" at once, so that leaving the desk brings no reminder.
    A rule of thumb: nobody checks what the person really does.
    """

    _CONFIDENCE = 0.65  # lower than any seen drift, because this one is a guess

    def __init__(self, hold_s: float) -> None:
        self._hold_s = hold_s
        self._looked_down = False
        self._lost_since: float | None = None

    def apply(self, event: AttentionEvent, looks_down: bool | None, now_s: float) -> AttentionEvent:
        """`looks_down` describes the pose in this picture, or is None when no face was found."""
        if looks_down is not None:
            self._looked_down = looks_down
            self._lost_since = None
            return event
        if self._lost_since is None:
            self._lost_since = now_s
        if not self._looked_down or now_s - self._lost_since >= self._hold_s:
            return event
        return AttentionEvent(event.timestamp, AttentionState.DRIFTING, self._CONFIDENCE, event.source)
