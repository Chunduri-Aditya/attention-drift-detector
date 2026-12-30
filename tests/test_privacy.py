"""What is stored, what a delete removes, and who may talk to the local server."""
import asyncio
import json
import runpy
import sys
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi import HTTPException

from attention_drift_detector.api import app as api
from attention_drift_detector.api.routes import sessions as routes
from attention_drift_detector.cli import main
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent, SessionRecord
from attention_drift_detector.session import deletion, session_db
from attention_drift_detector.session.session_db import SessionDB
from attention_drift_detector.session.session_report import SessionReportGenerator

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2026, 1, 1, 9, 0, 0)
MINE, NEIGHBOUR = "11111111-aaaa-4000-8000-000000000000", "11111112-aaaa-4000-8000-000000000000"


def test_the_report_names_what_is_really_stored(tmp_path):
    events = [AttentionEvent(START + timedelta(seconds=i), AttentionState.FOCUSED, 0.8) for i in range(3)]
    session = SessionRecord("abcdef123456", "demo", START, START + timedelta(seconds=3), 1.0, 0)

    html = SessionReportGenerator(tmp_path).generate(session, events).read_text(encoding="utf-8")

    assert "head pose" not in html and "gaze vector" not in html  # only written with --collect
    assert "times, labels and a score" in html
    assert "--collect" in html


@pytest.fixture()
def stored(tmp_path, monkeypatch):
    """Two sessions with a report and a training file each. Deletes are only written down, not done."""
    reports, sessions, asked_for = tmp_path / "reports", tmp_path / "sessions", []
    reports.mkdir()
    db = SessionDB(sessions / "attention_sessions.db")
    for session_id in (MINE, NEIGHBOUR):
        db.create_session(session_id, "sam-the-reader", START)
        db.bulk_insert_events(session_id, [AttentionEvent(START, AttentionState.FOCUSED, 0.8)])
        db.end_session(session_id, START + timedelta(minutes=1), 1.0, 0)
        (reports / f"session_{session_id[:8]}_20260101_090000.html").write_text("report")
        (sessions / f"training_{session_id[:8]}_20260101_090000.csv").write_text("rows")
    (reports / f"analytics_{MINE[:8]}.html").write_text("a page about many sessions")
    monkeypatch.setattr(deletion, "REPORTS_DIR", reports)
    monkeypatch.setattr(deletion, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(Path, "unlink", lambda self, missing_ok=False: asked_for.append(self.name))
    return db, asked_for


MY_FILES = ["session_11111111_20260101_090000.html", "training_11111111_20260101_090000.csv"]


def test_delete_takes_the_rows_the_report_and_the_training_file_of_one_session_only(stored):
    db, asked_for = stored

    deletion.delete_session_everything(MINE, db)

    assert sorted(asked_for) == MY_FILES
    assert db.get_session(MINE) is None and db.get_events(MINE) == []
    assert db.get_session(NEIGHBOUR) is not None and len(db.get_events(NEIGHBOUR)) == 1


@pytest.mark.parametrize("unknown", ["nobody", MINE[:8], "*", ""])
def test_delete_refuses_an_id_that_is_not_in_the_database(stored, unknown):
    db, asked_for = stored

    with pytest.raises(KeyError):
        deletion.delete_session_everything(unknown, db)

    assert asked_for == []


def test_a_deleted_session_can_not_be_read_from_the_database_file(stored, tmp_path):
    db, _ = stored

    for session_id in (MINE, NEIGHBOUR):
        deletion.delete_session_everything(session_id, db)

    for file in (tmp_path / "sessions").glob("attention_sessions.db*"):
        assert b"sam-the-reader" not in file.read_bytes(), file.name


def test_the_api_delete_removes_the_files_too(stored, monkeypatch):
    db, asked_for = stored
    monkeypatch.setattr(routes, "_db", db)

    routes.delete_session(MINE)

    assert sorted(asked_for) == MY_FILES
    with pytest.raises(HTTPException) as refused:
        routes.delete_session(MINE)
    assert refused.value.status_code == 404


def test_the_api_makes_no_report_for_a_session_without_labels(stored, tmp_path, monkeypatch):
    db, _ = stored
    pages = tmp_path / "pages"
    monkeypatch.setattr(routes, "_db", db)
    monkeypatch.setattr(routes, "_report_gen", SessionReportGenerator(pages))
    db.create_session("22222222-learning", "demo", START)
    db.end_session("22222222-learning", START + timedelta(seconds=9), None, 0)  # stopped while still learning

    with pytest.raises(HTTPException) as refused:
        routes.get_report("22222222-learning")

    assert refused.value.status_code == 404
    assert "no labels" in refused.value.detail
    assert list(pages.glob("*")) == []
    assert "100.0%" in routes.get_report(MINE).body.decode()  # one with labels still gets its page


def _sessions_command(monkeypatch, db, *options) -> None:
    monkeypatch.setattr(session_db, "SessionDB", lambda: db)
    monkeypatch.setattr(sys, "argv", ["attention-drift-detector", "sessions", *options])
    main.app()


@pytest.mark.parametrize(("answer", "deleted"), [("yes", True), ("y", False), ("", False)])
def test_the_command_asks_before_it_deletes(stored, monkeypatch, capsys, answer, deleted):
    db, asked_for = stored
    monkeypatch.setattr("builtins.input", lambda _question: answer)

    _sessions_command(monkeypatch, db, "--delete", MINE[:8])  # the short id is what the list shows

    assert (db.get_session(MINE) is None) is deleted
    assert sorted(asked_for) == (MY_FILES if deleted else [])
    assert ("Older trends pages" in capsys.readouterr().out) is deleted


def test_yes_skips_the_question(stored, monkeypatch):
    db, _ = stored
    monkeypatch.setattr("builtins.input", lambda _question: pytest.fail("asked"))

    _sessions_command(monkeypatch, db, "--delete", MINE, "--yes")

    assert db.get_session(MINE) is None


@pytest.mark.parametrize("unclear", ["1", "99999999", "11111111-not-this-one"])
def test_the_command_refuses_an_id_that_fits_no_single_session(stored, monkeypatch, capsys, unclear):
    db, asked_for = stored

    with pytest.raises(SystemExit) as stop:
        _sessions_command(monkeypatch, db, "--delete", unclear, "--yes")

    assert stop.value.code == 1
    assert asked_for == [] and len(db.list_sessions()) == 2
    assert "No session" in capsys.readouterr().out


def _ask(app, path: str, host: str, **more_headers: str) -> tuple[int, dict[str, str], str]:
    """One GET request, straight into the app: (status, headers, body). No port is opened."""
    headers = {"host": host, **more_headers}
    scope = {
        "type": "http", "http_version": "1.1", "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"", "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8765),
        "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
    }  # fmt: skip
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    answer = {name.decode(): value.decode() for name, value in sent[0]["headers"]}
    return sent[0]["status"], answer, b"".join(m.get("body", b"") for m in sent[1:]).decode()


@pytest.mark.parametrize(
    ("host", "status"),
    [("127.0.0.1:8765", 200), ("localhost:8765", 200), ("evil.example", 400), ("localhost.evil.example:8765", 400)],
)
def test_the_server_answers_only_when_called_by_a_local_name(host, status):
    assert _ask(api.app, "/health", host)[0] == status


def test_no_other_website_is_allowed_to_read_answers():
    status, headers, _ = _ask(api.app, "/sessions", "127.0.0.1:8765", origin="http://localhost")

    assert status == 200
    assert "access-control-allow-origin" not in headers


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the app is loaded a second time on purpose
@pytest.mark.parametrize(
    ("bind", "called", "status", "warned"),
    [
        ("127.0.0.1", "evil.example", 400, False),
        ("192.168.1.5", "192.168.1.5:8765", 200, True),
        ("192.168.1.5", "evil.example", 400, True),
        ("0.0.0.0", "any.example", 200, True),
        ("::", "any.example", 200, True),
        ("::1", "[::1]:8765", 200, False),
    ],
)
def test_serve_on_another_address_answers_there_and_warns(monkeypatch, capsys, bind, called, status, warned):
    monkeypatch.setenv("ATTENTION_ALLOWED_HOST", "")  # so that the change made by serve is undone
    monkeypatch.setattr("uvicorn.run", lambda *_args, **_options: None)
    monkeypatch.setattr(sys, "argv", ["attention-drift-detector", "serve", "--host", bind])

    main.app()

    fresh_app = runpy.run_module("attention_drift_detector.api.app")["app"]
    assert _ask(fresh_app, "/health", called)[0] == status
    assert ("can read and delete your sessions" in capsys.readouterr().out) is warned


def test_the_server_names_the_version_of_the_package():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

    assert api.app.version == declared
    assert json.loads(_ask(api.app, "/health", "localhost")[2])["version"] == declared
