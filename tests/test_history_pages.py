"""The trends page and the live page: odd names, empty history, no internet."""
import re
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import attention_drift_detector.api as api
from attention_drift_detector.cli.commands.analytics import analytics
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent, SessionRecord
from attention_drift_detector.session import analytics as analytics_module
from attention_drift_detector.session.analytics import SessionAnalytics
from attention_drift_detector.session.session_db import SessionDB
from attention_drift_detector.session.session_report import SessionReportGenerator

ODD_NAME = "a/b<x>"


@pytest.fixture()
def history(tmp_path, monkeypatch):
    """Call with focus shares. Returns the analytics over one finished 10 minute session for each."""
    db = SessionDB(tmp_path / "sessions.db")
    monkeypatch.setattr(analytics_module, "REPORTS_DIR", tmp_path / "reports")

    def fill(*focus_shares: float, user_id: str = "demo", days_ago: int = 0) -> SessionAnalytics:
        for n, share in enumerate(focus_shares):
            started = datetime.utcnow() - timedelta(days=days_ago + n, hours=1)
            session_id = f"{n:08d}-session"
            db.create_session(session_id, user_id, started)
            db.end_session(session_id, started + timedelta(minutes=10), share, 1)
        return SessionAnalytics(db)

    return fill


def _cards(page: Path) -> dict[str, str]:
    found = re.findall(r'"card-val">(.*?)</div><div class="card-lbl">(.*?)</div>', page.read_text(encoding="utf-8"))
    return {name: value for value, name in found}


def test_an_odd_user_name_gives_a_trends_page_and_no_raw_html(history, tmp_path):
    page = history(0.5, user_id=ODD_NAME).generate_report(user_id=ODD_NAME)

    assert page.parent == tmp_path / "reports"
    assert page.name.startswith("analytics_abx_")
    html = page.read_text(encoding="utf-8")
    assert "<x>" not in html
    assert "a/b&lt;x&gt;" in html


def test_an_odd_user_name_gives_a_session_report_and_no_raw_html(history, tmp_path):
    session = history(0.5, user_id=ODD_NAME).all_completed()[0]
    events = [AttentionEvent(session.started_at, AttentionState.FOCUSED, 0.8)]

    html = SessionReportGenerator(tmp_path / "reports").generate(session, events).read_text(encoding="utf-8")

    assert "<x>" not in html
    assert "a/b&lt;x&gt;" in html


def test_lengths_in_the_report_are_rounded_and_not_cut(tmp_path):
    start = datetime(2026, 1, 1, 9)  # a clip played a little fast: 8 labels in 7.8 seconds
    events = [AttentionEvent(start + timedelta(seconds=0.98 * n), AttentionState.FOCUSED, 0.8) for n in range(8)]
    session = SessionRecord("abcdef123456", "demo", start, start + timedelta(seconds=8), 1.0, 0)

    html = SessionReportGenerator(tmp_path).generate(session, events).read_text(encoding="utf-8")

    assert "<title>Focused, 0s to 8s</title>" in html


def test_a_session_without_any_focus_is_the_worst_one(history):
    worst = history(0.4, 0.0, 0.9).worst_sessions()

    assert [s.focus_ratio for s in worst] == [0.0, 0.4, 0.9]


def test_no_page_loads_anything_from_the_internet(history):
    trends = history(0.4, 0.9).generate_report().read_text(encoding="utf-8")
    dashboard = (Path(api.__file__).parent / "static" / "dashboard.html").read_text(encoding="utf-8")

    for page in (trends, dashboard):
        assert "://" not in page
        assert not re.findall(r"<(?:script|link|img|iframe)[^>]*(?:src|href)=", page)
        assert "Plotly" not in page


def test_trends_page_without_any_session(history):
    html = history().generate_report().read_text(encoding="utf-8")

    assert html.count("No session with a label yet.") == 2
    assert html.count("No session with a label in the last 14 days.") == 1
    assert "<svg" not in html


def test_the_14_day_chart_does_not_deny_an_older_session(history):
    html = history(0.9, days_ago=20).generate_report().read_text(encoding="utf-8")

    assert "No session with a label in the last 14 days." in html
    assert "yet." not in html
    assert html.count("<svg") == 2  # the other two charts show it


def test_trends_page_with_one_session_has_a_point_and_no_line(history):
    html = history(0.4).generate_report().read_text(encoding="utf-8")

    assert html.count("<svg") == 3
    assert "<polyline" not in html
    assert ": 40% focus, 1 session</title>" in html


def test_trends_page_with_two_sessions_draws_all_three_charts(history):
    html = history(0.4, 0.0).generate_report().read_text(encoding="utf-8")

    assert html.count("<polyline") == 1
    assert "<title>00000001: 10.0 minutes, 0% focus</title>" in html
    assert ":00 to " in html  # a bar of the chart by hour
    assert "nan" not in html


def test_a_week_without_a_label_is_not_shown_as_0_percent(history, monkeypatch, capsys):
    trends = history(0.9, days_ago=9)

    cards = _cards(trends.generate_report())
    monkeypatch.setattr(analytics_module, "SessionAnalytics", lambda: trends)
    analytics(Namespace(user_id=None, no_report=True, open=False))
    printed = capsys.readouterr().out

    assert (cards["Sessions (7d)"], cards["All sessions"]) == ("0", "1")
    assert (cards["Avg focus (7d)"], cards["Best session (7d)"]) == ("—", "—")
    assert "No session with a label in the last 7 days." in printed
    assert "yet" not in printed
    assert "All-time sessions: 1" in printed


def test_a_week_with_0_percent_focus_is_shown_as_0_percent(history):
    cards = _cards(history(0.0).generate_report())

    assert (cards["Avg focus (7d)"], cards["Best session (7d)"]) == ("0%", "0%")
