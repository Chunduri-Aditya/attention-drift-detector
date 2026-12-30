"""When reminders come. The real pipeline loop with a pretend camera and a pretend clock."""
from datetime import datetime

import numpy as np
import pytest

from attention_drift_detector.alerts import nudge_system
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent
from attention_drift_detector.pipelines import realtime_pipeline
from attention_drift_detector.state_estimation.drift_event_detector import DriftEventDetector
from attention_drift_detector.tracking.face_mesh_extractor import FaceMeshExtractor, FaceMeshResult

FOCUSED, DRIFTING, ABSENT = AttentionState.FOCUSED, AttentionState.DRIFTING, AttentionState.ABSENT


@pytest.fixture()
def reminders(monkeypatch):
    """Call with [(seconds, state), ...] and pictures per second. Returns [(kind, second it came), ...]."""
    clock, state, sent = [1000.0], [FOCUSED], []

    class PretendCamera(webcam_capture.WebcamCapture):
        def __enter__(self):
            return self

        def frames(self):
            for seconds, now in script:
                for _ in range(int(seconds * rate)):
                    state[0] = now
                    yield np.zeros((48, 64, 3), np.uint8)
                    clock[0] += 1 / rate

    nobody = FaceMeshResult(landmarks_px=None, face_visibility=0.0, image_size=(64, 48))
    monkeypatch.setattr(webcam_capture, "WebcamCapture", PretendCamera)
    monkeypatch.setattr(FaceMeshExtractor, "extract", lambda _self, _frame: nobody)
    monkeypatch.setattr(
        realtime_pipeline.AttentionClassifier, "predict",
        lambda _self, features: AttentionEvent(features.timestamp, state[0], 0.8),
    )
    monkeypatch.setattr(realtime_pipeline.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(nudge_system, "send_nudge", lambda: sent.append(("nudge", clock[0] - 1000)))
    monkeypatch.setattr(nudge_system, "send_break_suggestion", lambda: sent.append(("break", clock[0] - 1000)))

    def run(steps, fps=30):
        nonlocal script, rate
        script, rate = steps, fps
        realtime_pipeline.run_realtime_pipeline(calibrate=False, show_preview=False, save_session=False)
        return sent

    script, rate = [], 30
    return run


def test_a_reminder_blocked_by_the_quiet_time_comes_when_it_ends(reminders):
    sent = reminders([(6, DRIFTING), (2, FOCUSED), (600, DRIFTING)])

    # The second drift starts at second 8, inside the 3 quiet minutes.
    assert sent == [("nudge", pytest.approx(5, abs=0.5)), ("nudge", pytest.approx(185, abs=1))]


def test_no_late_reminder_when_the_drift_ended_inside_the_quiet_time(reminders):
    assert len(reminders([(6, DRIFTING), (2, FOCUSED), (100, DRIFTING), (200, FOCUSED)])) == 1


def test_third_reminder_with_only_short_focus_between_suggests_a_break(reminders):
    sent = reminders([(6, DRIFTING), (2, FOCUSED), (180, DRIFTING), (2, FOCUSED), (200, DRIFTING)])

    assert [kind for kind, _ in sent] == ["nudge", "nudge", "break"]


def test_a_minute_of_unbroken_focus_starts_the_break_count_again(reminders):
    sent = reminders([(6, DRIFTING), (200, FOCUSED), (6, DRIFTING), (200, FOCUSED), (6, DRIFTING)])

    assert [kind for kind, _ in sent] == ["nudge", "nudge", "nudge"]


@pytest.mark.parametrize("fps", [8, 15, 60])
def test_five_seconds_are_five_seconds_at_any_picture_rate(reminders, fps):
    sent = reminders([(4, DRIFTING), (3, FOCUSED), (8, DRIFTING), (10, FOCUSED)], fps)

    assert sent == [("nudge", pytest.approx(12.5, abs=0.7))]


def test_rearm_lets_the_same_drift_fire_again():
    detector = DriftEventDetector(drift_seconds_threshold=3.0, fps=1)
    drifting = AttentionEvent(datetime(2026, 1, 1), DRIFTING, 0.8)
    assert [detector.update(drifting) for _ in range(4)] == [False, False, True, False]

    detector.rearm()

    assert [detector.update(drifting) for _ in range(2)] == [True, False]
