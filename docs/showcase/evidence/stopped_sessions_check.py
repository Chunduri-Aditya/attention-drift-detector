"""
What is left of a session that ends badly? The real command on the sample clip, stopped with
Ctrl+C, by force, and with Ctrl+C while it still learns. Each in its own empty data folder.

    .venv/bin/python docs/showcase/evidence/stopped_sessions_check.py     (from the project folder)
"""
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attention_drift_detector.session.analytics import SessionAnalytics
from attention_drift_detector.session.session_db import SessionDB

for name, stop, seconds, options in [
    ("Ctrl+C", signal.SIGINT, 12, ["--no-calibrate"]),
    ("killed by force", signal.SIGKILL, 36, ["--no-calibrate"]),
    ("Ctrl+C while learning, which takes 30 seconds,", signal.SIGINT, 12, []),
]:
    data = tempfile.mkdtemp(prefix="attention-stop-")
    process = subprocess.Popen(
        [sys.executable, "-m", "attention_drift_detector.cli.main", "realtime", "--video", "samples/drawn_person.mp4",
         *options, "--no-preview", "--no-open"],
        cwd=ROOT, env={**os.environ, "ATTENTION_DATA_DIR": data}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    time.sleep(seconds)
    process.send_signal(stop)
    out, _ = process.communicate(timeout=30)
    db = SessionDB(Path(data) / "sessions" / "attention_sessions.db")
    session = db.list_sessions()[0]
    print(f"{name} after about {seconds} seconds")
    print(f"  labels stored:  {len(db.get_events(session.session_id))}, one per second")
    print(f"  end time:       {'stored' if session.ended_at else 'missing'}")
    print(f"  focus share:    {'missing' if session.focus_ratio is None else f'{session.focus_ratio:.0%}'}")
    print(f"  in the trends:  {'yes' if SessionAnalytics(db).all_completed() else 'no'}")
    print(f"  report page:    {'written' if 'report saved' in out else 'none'}")
    print(f"  exit code:      {process.returncode}")
    print(f"  program said:   {'stopped, session saved' if 'stopped, session saved' in out else 'nothing'}\n")
