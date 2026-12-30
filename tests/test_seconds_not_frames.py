"""The 5 seconds, the 1 second vote and the calibration are measured in seconds, not in pictures."""
from datetime import datetime

import cv2
import pytest

from attention_drift_detector.alerts import notifier
from attention_drift_detector.alerts.nudge_throttler import NudgeThrottler
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent, FrameFeatures
from attention_drift_detector.pipelines import realtime_pipeline
from attention_drift_detector.session.session_db import SessionDB
from attention_drift_detector.state_estimation.calibrator import Calibrator
from attention_drift_detector.state_estimation.drift_event_detector import DriftEventDetector
from attention_drift_detector.state_estimation.temporal_smoother import TemporalSmoother
from samples.compare_with_script import CALIBRATION_SECONDS, compare
from samples.make_sample_clip import SCRIPT, H, W, draw, pose_at

FOCUSED, DRIFTING = AttentionState.FOCUSED, AttentionState.DRIFTING


def _event(state: AttentionState) -> AttentionEvent:
    return AttentionEvent(datetime(2026, 1, 1), state, 0.8)


def _face(visible: bool = True) -> FrameFeatures:
    return FrameFeatures(datetime(2026, 1, 1), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), False, 1.0 if visible else 0.0)


def test_the_drawn_clip_at_15_pictures_a_second_gets_the_same_result(tmp_path, monkeypatch):
    # Used to end with no reminder at all: 8 seconds on the phone were only 120 pictures.
    fps, clip = 15, tmp_path / "slow.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for n in range(int(sum(step[0] for step in SCRIPT) * fps)):
        _, pitch, yaw = pose_at(n / fps)
        writer.write(draw(pitch, yaw))
    writer.release()
    db = SessionDB(tmp_path / "clip.db")
    monkeypatch.setattr(realtime_pipeline, "SessionDB", lambda: db)
    monkeypatch.setattr(webcam_capture.time, "sleep", lambda _s: None)
    monkeypatch.setattr(notifier, "_SYSTEM", "test")

    realtime_pipeline.run_realtime_pipeline(
        video_path=str(clip), calibration_seconds=CALIBRATION_SECONDS, show_preview=False, generate_report=False
    )

    session = db.list_sessions()[0]
    events = db.get_events(session.session_id)
    assert len(events) == 40  # one per second after the 5 seconds of calibration
    for span, action, expected, given in compare(events):
        assert given[expected] >= sum(given.values()) - 1, (span, action, given)
    assert session.drift_events == 1


@pytest.mark.parametrize("fps", [5, 15, 60])
def test_drift_fires_after_five_seconds(fps):
    detector = DriftEventDetector(drift_seconds_threshold=5.0, fps=30)
    fired = [n / fps for n in range(10 * fps) if detector.update(_event(DRIFTING), now_s=n / fps)]

    assert fired == [pytest.approx(5.0, abs=1 / fps)]


def test_the_vote_covers_one_second():
    smoother = TemporalSmoother(window_size=30, window_s=1.0)
    for n in range(10):  # one second of drift at 10 pictures a second, then focus
        smoother.push(_event(DRIFTING), now_s=n / 10)

    changed = next(n for n in range(10, 30) if smoother.push(_event(FOCUSED), now_s=n / 10).state == FOCUSED)

    assert changed / 10 == pytest.approx(1.5, abs=0.2)


def test_quiet_time_runs_on_the_given_clock():
    throttler = NudgeThrottler(cooldown_s=180.0, max_consecutive_nudges=3)
    throttler.mark_nudged(now_s=5.0)

    assert throttler.can_nudge(now_s=100.0) == (False, 85.0)
    assert throttler.can_nudge(now_s=185.0) == (True, 0.0)


@pytest.mark.parametrize("fps", [5, 30])
def test_calibration_takes_its_length_in_seconds(fps):
    calibrator = Calibrator(window_seconds=4.0)
    done = next(n / fps for n in range(100 * fps) if calibrator.update(_face(), now_s=n / fps))

    assert done == pytest.approx(4.0, abs=2 / fps)


def test_calibration_counts_only_time_with_a_face():
    calibrator = Calibrator(window_seconds=4.0)
    for n in range(300):
        assert not calibrator.update(_face(visible=n < 60), now_s=n / 30)  # a face for 2 seconds, then none

    assert calibrator.progress == pytest.approx(0.5, abs=0.02)
    assert calibrator.seconds_remaining == pytest.approx(2.0, abs=0.1)


def test_a_frozen_camera_does_not_finish_the_calibration():
    calibrator = Calibrator(window_seconds=4.0)
    calibrator.update(_face(), now_s=0.0)

    assert not calibrator.update(_face(), now_s=60.0)
    assert calibrator.seconds_remaining == pytest.approx(3.5)
