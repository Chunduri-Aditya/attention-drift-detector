"""
What does a session leave on the disk, does it call out, and what does a delete remove?

    .venv/bin/python docs/showcase/evidence/privacy_check.py     (from the project folder)

Plays the drawn clip through the normal command in a temporary data folder. The
delete at the end is real for the database. For the files it is only written
down: this script removes no file.
"""
import asyncio
import contextlib
import io
import os
import socket
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
DATA = Path(tempfile.mkdtemp(prefix="privacy-check-"))
os.environ["ATTENTION_DATA_DIR"] = str(DATA)

from attention_drift_detector.alerts import notifier
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.cli import main

calls_out = []


def refuse(*args, **_options):
    calls_out.append(args[-1])
    raise OSError("the network is blocked in this check")


real_connect, real_lookup = socket.socket.connect, socket.getaddrinfo
socket.socket.connect, socket.getaddrinfo = refuse, refuse
webcam_capture.time.sleep = lambda _s: None  # do not wait for real time
notifier._SYSTEM = "no pop-up"
sys.argv = [
    "attention-drift-detector", "realtime", "--video", str(ROOT / "samples" / "drawn_person.mp4"),
    "--calibration-seconds", "5", "--collect", "--quiet", "--no-preview", "--no-open",
]  # fmt: skip
with contextlib.redirect_stdout(io.StringIO()):
    main.app()
socket.socket.connect, socket.getaddrinfo = real_connect, real_lookup


def left() -> list[str]:
    return sorted(str(file.relative_to(DATA)) for file in DATA.rglob("*") if file.is_file())


print("1. The sample clip with every network call of Python blocked (calls made by compiled parts would not show)")
print(f"   tries to reach another computer: {len(calls_out)}")

print("\n2. Files left by that session, with --collect")
for name in left():
    print(f"   {name}")

from attention_drift_detector.session.deletion import delete_session_everything
from attention_drift_detector.session.session_db import SessionDB

db = SessionDB()
session_id = db.list_sessions()[0].session_id
print("\n3. Deleting the session")
print(f"   before: {len(db.list_sessions())} session, {len(db.get_events(session_id))} stored labels")
removed = []
Path.unlink = lambda self, missing_ok=False: removed.append(str(self.relative_to(DATA)))
delete_session_everything(session_id, db)
print(f"   after:  {len(db.list_sessions())} sessions, {len(db.get_events(session_id))} stored labels")
for name in removed:
    print(f"   file asked to be removed: {name}")
print(f"   files of the session it would miss: {[n for n in left() if session_id[:8] in n and n not in removed]}")

from attention_drift_detector.api.app import app


def status(host: str) -> int:
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/sessions", "query_string": b"", "headers": [(b"host", host.encode())]}
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"]


print("\n4. The local server, asked for the list of sessions (200 is an answer, 400 a refusal)")
for host in ("127.0.0.1:8765", "localhost:8765", "a-website.example"):
    print(f"   called as {host:<20}{status(host)}")
