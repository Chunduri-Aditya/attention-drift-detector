"""Times are stored in UTC and shown in the time of the computer. Here that is India, UTC plus 5:30."""
import sys
import time
from datetime import datetime, timedelta

import pytest

from attention_drift_detector.api import stream
from attention_drift_detector.api.routes import sessions as routes
from attention_drift_detector.cli import main
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent
from attention_drift_detector.session import analytics as analytics_module
from attention_drift_detector.session import session_db
from attention_drift_detector.session.analytics import SessionAnalytics
from attention_drift_detector.session.session_db import SessionDB
from attention_drift_detector.session.session_report import SessionReportGenerator

pytestmark = pytest.mark.skipif(not hasattr(time, "tzset"), reason="this system can not change its time zone for a test")


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """One session, started yesterday at 20:00 UTC. In India it was already 1:30 of today."""
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    db = SessionDB(tmp_path / "sessions.db")
    started = datetime.utcnow().replace(hour=20, minute=0, second=0, microsecond=0) - timedelta(days=1)
    db.create_session("11111111-session", "demo", started)
    db.bulk_insert_events("11111111-session", [AttentionEvent(started, AttentionState.FOCUSED, 0.8)])
    db.end_session("11111111-session", started + timedelta(minutes=10), 0.5, 0)
    monkeypatch.setattr(session_db, "SessionDB", lambda: db)
    monkeypatch.setattr(analytics_module, "SessionDB", lambda: db)
    monkeypatch.setattr(analytics_module, "REPORTS_DIR", tmp_path)
    yield db
    monkeypatch.undo()
    time.tzset()


@pytest.fixture()
def shown(db) -> str:
    return (db.list_sessions()[0].started_at + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d 01:30")


def test_trends_group_by_local_hour_and_day(db, shown):
    trends = SessionAnalytics(db)

    assert [hour["hour"] for hour in trends.focus_by_hour()] == [1]
    assert [day["date"] for day in trends.focus_trend() if day["n_sessions"]] == [shown[:10]]
    page = trends.generate_report().read_text(encoding="utf-8")
    assert shown in page
    assert "UTC" not in page


def test_the_session_report_shows_local_time(db, shown, tmp_path):
    session = db.list_sessions()[0]

    page = SessionReportGenerator(tmp_path).generate(session, db.get_events(session.session_id)).read_text(encoding="utf-8")

    assert f"{shown}:00" in page
    assert "UTC" not in page


@pytest.mark.parametrize("command", [["sessions"], ["analytics", "--no-report"], ["sessions", "--delete", "11111111"]])
def test_the_commands_show_local_time(db, shown, monkeypatch, capsys, command):
    monkeypatch.setattr("builtins.input", lambda _question: "no")
    monkeypatch.setattr(sys, "argv", ["attention-drift-detector", *command])

    main.app()

    assert shown in capsys.readouterr().out


def test_the_api_says_that_its_times_are_utc(db, monkeypatch):
    monkeypatch.setattr(routes, "_db", db)
    stored = db.list_sessions()[0]

    [session] = routes.list_sessions()
    [event] = routes.get_events(session.session_id)

    assert session.started_at == stored.started_at.isoformat() + "Z"
    assert session.ended_at == stored.ended_at.isoformat() + "Z"
    assert event.timestamp == stored.started_at.isoformat() + "Z"
    stream.clear_live_state()
    assert stream._live["updated_at"].endswith("Z")
