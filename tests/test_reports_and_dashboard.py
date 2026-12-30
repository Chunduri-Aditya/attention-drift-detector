"""The session report loads nothing from the internet, and the dashboard asks for addresses that exist."""
import re
from datetime import datetime, timedelta
from pathlib import Path

import attention_drift_detector.api as api
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent, SessionRecord
from attention_drift_detector.session.session_report import SessionReportGenerator

START = datetime(2026, 1, 1, 9, 0, 0)


def test_session_report_loads_nothing_from_the_internet(tmp_path):
    states = [AttentionState.FOCUSED] * 6 + [AttentionState.DRIFTING] * 3 + [AttentionState.ABSENT]
    events = [AttentionEvent(START + timedelta(seconds=i), s, 0.8) for i, s in enumerate(states)]
    session = SessionRecord("abcdef123456", "demo", START, START + timedelta(seconds=10), 0.6, 1)

    html = SessionReportGenerator(tmp_path).generate(session, events).read_text(encoding="utf-8")

    assert "http" not in html
    assert "<title>Focused, 0s to 6s</title>" in html
    assert "<title>Drifting, 6s to 9s</title>" in html
    assert "60.0%" in html


def test_dashboard_only_calls_routes_that_exist():
    from attention_drift_detector.api.app import app

    page = (Path(api.__file__).parent / "static" / "dashboard.html").read_text(encoding="utf-8")
    called = {url.split("?")[0] for url in re.findall(r'fetch\("([^"]+)"\)', page)}
    assert called
    assert called <= set(app.openapi()["paths"])
