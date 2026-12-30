"""
Which seconds of the newest demo session differ from the script?

    ATTENTION_DATA_DIR=demo_output python docs/showcase/evidence/late_seconds_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from attention_drift_detector.session.session_db import SessionDB
from samples.compare_with_script import CALIBRATION_SECONDS, expected_state
from samples.make_sample_clip import SCRIPT

db = SessionDB()
session = db.list_sessions(limit=1)[0]
expected, changes = [], []
for seconds, action, _, _ in SCRIPT:
    changes.append(len(expected))
    expected += [expected_state(action)] * int(seconds)
different = [
    second
    for second, event in enumerate(db.get_events(session.session_id), start=CALIBRATION_SECONDS)
    if event.state != expected[second]
]
print("session", session.session_id[:8])
print("seconds with another label than the script:", different)
print("seconds at which the script changes:       ", changes[1:])
