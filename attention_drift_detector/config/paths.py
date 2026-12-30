from __future__ import annotations

import os
from pathlib import Path


def data_root(package_parent: Path) -> Path:
    """The project folder when the program runs from it. An installed copy uses a folder in your home."""
    if (package_parent / "pyproject.toml").is_file():
        return package_parent
    return Path.home() / ".attention-drift-detector"


# Set ATTENTION_DATA_DIR to keep sessions and reports somewhere else (the demo does).
BASE_DIR = Path(os.environ.get("ATTENTION_DATA_DIR") or data_root(Path(__file__).resolve().parents[2]))

SESSIONS_DIR = BASE_DIR / "sessions"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_STORE_DIR = BASE_DIR / "models_store"
MODELS_DIR = MODELS_STORE_DIR  # alias used by ML modules

# Single SQLite database for all sessions (WAL mode, privacy-safe)
DB_PATH = SESSIONS_DIR / "attention_sessions.db"


def session_db_path(user_id: str, session_id: str) -> Path:
    return SESSIONS_DIR / user_id / f"{session_id}.db"


def session_report_path(session_id: str, timestamp_str: str) -> Path:
    return REPORTS_DIR / f"{session_id}_{timestamp_str}.json"


def attention_model_weights(version: str = "1") -> Path:
    return MODELS_STORE_DIR / f"attention_classifier_v{version}.pt"


