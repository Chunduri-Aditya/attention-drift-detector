"""Times are stored in UTC, without saying so. These two are for showing them and for handing them out."""
from __future__ import annotations

from datetime import datetime, timezone


def local_time(stored: datetime) -> datetime:
    """The same moment on this computer's clock."""
    return stored.replace(tzinfo=timezone.utc).astimezone()


def utc_text(stored: datetime) -> str:
    """For other programs: with the Z that marks UTC, so that they do not read it as local time."""
    return stored.isoformat() + "Z"
