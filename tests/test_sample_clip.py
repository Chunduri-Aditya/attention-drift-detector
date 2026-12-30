"""End to end: the real pipeline on the drawn sample clip. No camera needed."""
from pathlib import Path

from attention_drift_detector.alerts import notifier
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.pipelines import realtime_pipeline
from attention_drift_detector.session.session_db import SessionDB
from samples.compare_with_script import CALIBRATION_SECONDS, compare

CLIP = Path(__file__).resolve().parents[1] / "samples" / "drawn_person.mp4"


def test_labels_and_nudges_follow_the_script(tmp_path, monkeypatch):
    db = SessionDB(tmp_path / "clip.db")
    monkeypatch.setattr(realtime_pipeline, "SessionDB", lambda: db)
    monkeypatch.setattr(webcam_capture.time, "sleep", lambda _s: None)  # do not wait for real time
    monkeypatch.setattr(notifier, "_SYSTEM", "test")  # print the nudge, no desktop pop up

    realtime_pipeline.run_realtime_pipeline(
        video_path=str(CLIP),
        calibration_seconds=CALIBRATION_SECONDS,
        show_preview=False,
        generate_report=False,
    )

    session = db.list_sessions()[0]
    # A label is a vote over the last second, so the first second of a step may still
    # carry the old label. Every other second must match.
    for span, action, expected, given in compare(db.get_events(session.session_id)):
        assert given[expected] >= sum(given.values()) - 1, (span, action, given)
    # One nudge for 8 s on the phone. None for the 2 s glance or the empty chair.
    assert session.drift_events == 1
