"""A head tilted so far down that the face is lost still counts as drifting. The drawn face, a pretend clock."""
import csv

import pytest

from attention_drift_detector.alerts import notifier
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.pipelines import realtime_pipeline
from attention_drift_detector.session.data_collector import DataCollector
from attention_drift_detector.session.session_db import SessionDB
from samples.make_sample_clip import draw

FOCUSED, DRIFTING, ABSENT = AttentionState.FOCUSED, AttentionState.DRIFTING, AttentionState.ABSENT
FPS = 4


@pytest.fixture()
def watch(tmp_path, monkeypatch):
    """Call with [(seconds, pitch, yaw), ...]. Returns (one label per second, number of reminders)."""
    clock, db = [1000.0], SessionDB(tmp_path / "lap.db")

    class PretendCamera(webcam_capture.WebcamCapture):
        def __enter__(self):
            return self

        def frames(self):
            for seconds, pitch, yaw in script:
                picture = draw(pitch, yaw)
                for _ in range(seconds * FPS):
                    yield picture.copy()
                    clock[0] += 1 / FPS

    monkeypatch.setattr(webcam_capture, "WebcamCapture", PretendCamera)
    monkeypatch.setattr(realtime_pipeline, "SessionDB", lambda: db)
    monkeypatch.setattr(realtime_pipeline.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(notifier, "_SYSTEM", "test")

    def run(steps, **options):
        nonlocal script
        script = steps
        options = {"calibrate": False, **options}
        realtime_pipeline.run_realtime_pipeline(show_preview=False, generate_report=False, **options)
        session = db.list_sessions()[0]
        return [e.state for e in db.get_events(session.session_id)], session.drift_events

    script = []
    return run


@pytest.mark.parametrize("options", [{}, {"calibrate": True, "calibration_seconds": 2}], ids=["fixed", "calibrated"])
def test_face_lost_while_looking_down_stays_drifting_for_a_minute(watch, options):
    labels, reminders = watch([(5, 0, 0), (2, -44, 0), (70, -60, 0)], **options)

    first = labels.index(DRIFTING)
    held = labels[first:]
    assert labels[:first] == [FOCUSED] * first
    assert held.index(ABSENT) == pytest.approx(62, abs=1)  # 2 seconds with a face, then 60 without
    assert set(held[held.index(ABSENT):]) == {ABSENT}
    assert reminders == 1


@pytest.mark.parametrize(
    "steps", [[(5, 0, 0), (12, None, 0)], [(5, 0, 0), (2, 0, 68), (12, 0, 85)], [(5, 0, 0), (2, 40, 0), (12, 80, 0)]],
    ids=["leaves from the middle", "turned away", "looking up"],
)
def test_face_lost_from_any_other_pose_is_absent(watch, steps):
    labels, reminders = watch(steps)

    assert labels[-10:] == [ABSENT] * 10
    assert reminders == 0


def test_training_files_leave_out_labels_that_are_a_guess(watch, tmp_path, monkeypatch):
    monkeypatch.setattr(realtime_pipeline, "DataCollector", lambda session_id: DataCollector(session_id, tmp_path))

    watch([(5, 0, 0), (2, -44, 0), (10, -60, 0), (5, 0, 0), (5, None, 0)], collect=True)

    with next(tmp_path.glob("training_*.csv")).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["state"] for row in rows if float(row["face_visibility"]) == 0} == {"absent"}
    assert {row["state"] for row in rows if float(row["face_visibility"]) > 0} == {"focused", "drifting"}
