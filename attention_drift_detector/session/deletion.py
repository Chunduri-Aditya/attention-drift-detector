"""Delete one session: its rows in the database, its report pages and its training files."""
from __future__ import annotations

from pathlib import Path

from ..config.paths import REPORTS_DIR, SESSIONS_DIR
from .session_db import SessionDB


def session_files(session_id: str) -> list[Path]:
    """The files that belong to one session. Their names carry the first 8 characters of its id."""
    short_id = session_id[:8]
    return [
        *REPORTS_DIR.glob(f"session_{short_id}_*.html"),
        *SESSIONS_DIR.glob(f"training_{short_id}_*.csv"),
    ]


def delete_session_everything(session_id: str, db: SessionDB) -> None:
    """Raises KeyError for an id that is not in the database, before anything is removed."""
    if db.get_session(session_id) is None:
        raise KeyError(session_id)
    # Files first: if one can not be removed, the session is still listed and can be tried again.
    for file in session_files(session_id):
        file.unlink(missing_ok=True)
    db.delete_session(session_id)
