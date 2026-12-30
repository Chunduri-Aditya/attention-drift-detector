"""The session survives being stopped or interrupted. The real pipeline on the drawn clip."""
from datetime import datetime
from pathlib import Path

import pytest

from attention_drift_detector.alerts import notifier
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import FrameFeatures
from attention_drift_detector.pipelines import realtime_pipeline
from attention_drift_detector.session.analytics import SessionAnalytics
from attention_drift_detector.session.session_db import SessionDB
from attention_drift_detector.state_estimation.calibrator import Calibrator
from attention_drift_detector.state_estimation.temporal_smoother import TemporalSmoother
from attention_drift_detector.tracking.face_mesh_extractor import FaceMeshExtractor, FaceMeshResult
from samples.make_sample_clip import H, W, draw

CLIP = str(Path(__file__).resolve().parents[1] / "samples" / "drawn_person.mp4")


@pytest.fixture()
def db(tmp_path, monkeypatch) -> SessionDB:
    db = SessionDB(tmp_path / "clip.db")
    monkeypatch.setattr(realtime_pipeline, "SessionDB", lambda: db)
    monkeypatch.setattr(webcam_capture.time, "sleep", lambda _s: None)  # do not wait for real time
    monkeypatch.setattr(notifier, "_SYSTEM", "test")  # print the nudge, no desktop pop up
    return db


def _stop_after(frames: int, error: type[BaseException], monkeypatch) -> None:
    real_push, seen = TemporalSmoother.push, []

    def push(self, *args, **kwargs):
        if len(seen) == frames:
            raise error("stopped by the test")
        seen.append(1)
        return real_push(self, *args, **kwargs)

    monkeypatch.setattr(TemporalSmoother, "push", push)


def _run(**options) -> None:
    options = {"video_path": CLIP, "calibrate": False, "show_preview": False, "generate_report": False, **options}
    realtime_pipeline.run_realtime_pipeline(**options)


def test_ctrl_c_keeps_the_session(db, monkeypatch, capsys):
    _stop_after(60, KeyboardInterrupt, monkeypatch)

    _run()

    session = db.list_sessions()[0]
    assert session.ended_at is not None
    assert session.focus_ratio == 1.0
    assert len(db.get_events(session.session_id)) == 2
    assert "stopped, session saved" in capsys.readouterr().out


def test_ctrl_c_in_dummy_mode_keeps_the_session(db, monkeypatch):
    _stop_after(60, KeyboardInterrupt, monkeypatch)

    _run(use_dummy=True)

    session = db.list_sessions()[0]
    assert session.ended_at is not None
    assert db.get_events(session.session_id)


def test_a_crash_keeps_what_was_gathered(db, monkeypatch):
    _stop_after(60, ValueError, monkeypatch)

    with pytest.raises(ValueError):
        _run()

    session = db.list_sessions()[0]
    assert session.ended_at is not None
    assert len(db.get_events(session.session_id)) == 2


def test_events_are_written_while_the_session_runs_and_never_twice(db, monkeypatch):
    nobody = FaceMeshResult(landmarks_px=None, face_visibility=0.0, image_size=(640, 480))
    monkeypatch.setattr(FaceMeshExtractor, "extract", lambda _self, _frame: nobody)  # labels do not matter here
    batches = []
    real_insert = db.bulk_insert_events
    monkeypatch.setattr(
        db, "bulk_insert_events", lambda session_id, events: (batches.append(len(events)), real_insert(session_id, events))
    )

    _run()

    events = db.get_events(db.list_sessions()[0].session_id)
    assert batches == [30, 15]  # a 45 second clip, one event per second
    assert len({e.timestamp for e in events}) == len(events) == 45


def test_a_clip_that_will_not_open_leaves_no_session(db, capsys):
    with pytest.raises(SystemExit) as stop:
        _run(video_path="missing.mp4", collect=True)

    assert stop.value.code == 1
    assert db.list_sessions() == []
    out = capsys.readouterr().out
    assert "Could not open the video file: missing.mp4" in out
    assert "[collect]" not in out  # no empty training file either


def test_a_camera_that_will_not_open_says_where_to_allow_it(db, monkeypatch, capsys):
    class NoCamera:
        def __init__(self, _index: int) -> None: ...
        def set(self, *_args) -> None: ...
        def isOpened(self) -> bool:
            return False

    monkeypatch.setattr(webcam_capture.cv2, "VideoCapture", NoCamera)

    with pytest.raises(SystemExit) as stop:
        _run(video_path=None)

    assert stop.value.code == 1
    assert db.list_sessions() == []
    assert "System Settings, Privacy and Security, Camera" in capsys.readouterr().out


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_face_model_that_does_not_load_leaves_no_session_and_no_open_camera(db, monkeypatch, capsys, error):
    def broken(_self) -> None:
        raise error("stopped by the test")

    opened = []
    real_enter = webcam_capture.WebcamCapture.__enter__
    monkeypatch.setattr(webcam_capture.WebcamCapture, "__enter__", lambda self: (opened.append(self), real_enter(self))[1])
    monkeypatch.setattr(FaceMeshExtractor, "__init__", broken)

    with pytest.raises(error):
        _run(collect=True)

    assert db.list_sessions() == []
    assert "[collect]" not in capsys.readouterr().out  # no empty training file either
    assert all(camera._capture is None for camera in opened)


@pytest.fixture()
def empty_room(tmp_path) -> str:
    """Twelve seconds of a clip in which nobody is ever seen."""
    clip = tmp_path / "empty.mp4"
    writer = webcam_capture.cv2.VideoWriter(str(clip), webcam_capture.cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for _ in range(120):
        writer.write(draw(None, 0.0))
    writer.release()
    return str(clip)


def test_calibration_without_a_face_gives_up_and_the_session_goes_on(db, empty_room, capsys):
    _run(video_path=empty_room, calibrate=True, calibration_seconds=2)

    session = db.list_sessions()[0]
    events = db.get_events(session.session_id)
    assert [e.state for e in events] == [AttentionState.ABSENT] * 8  # gave up after 4 of the 12 seconds
    out = capsys.readouterr().out
    assert "no face, move into view" in out
    assert "gave up" in out and "standard limits" in out
    assert "calibrated=no" in out


def test_max_seconds_also_ends_a_calibration(db, empty_room, monkeypatch):
    seen = []
    real_push = TemporalSmoother.push
    monkeypatch.setattr(TemporalSmoother, "push", lambda self, *args: (seen.append(1), real_push(self, *args))[1])

    _run(video_path=empty_room, calibrate=True, calibration_seconds=30, max_seconds=3)

    assert len(seen) == 31  # 3 seconds at 10 pictures a second, not the whole clip
    assert db.list_sessions()[0].ended_at is not None


@pytest.mark.parametrize("ctrl_c", [True, False])
def test_a_session_stopped_while_learning_has_no_focus_share(db, monkeypatch, capsys, ctrl_c):
    if ctrl_c:
        _stop_after(60, KeyboardInterrupt, monkeypatch)

    _run(calibrate=True, calibration_seconds=30, max_seconds=None if ctrl_c else 3)

    session = db.list_sessions()[0]
    assert session.ended_at is not None
    assert session.focus_ratio is None  # no label came yet, which is not the same as 0% focus
    assert SessionAnalytics(db).all_completed() == []
    out = capsys.readouterr().out
    assert "focus=0.0%" not in out
    assert "No label was recorded" in out


def test_the_preview_says_that_no_face_is_seen(db, empty_room, monkeypatch):
    written = []
    real_put_text = webcam_capture.cv2.putText
    monkeypatch.setattr(
        webcam_capture.cv2, "putText", lambda img, text, *rest: (written.append(text), real_put_text(img, text, *rest))[1]
    )
    monkeypatch.setattr(webcam_capture.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(webcam_capture.cv2, "waitKey", lambda _ms: 0)
    monkeypatch.setattr(webcam_capture.cv2, "destroyAllWindows", lambda: None)

    _run(video_path=empty_room, calibrate=True, calibration_seconds=2, show_preview=True)

    assert any("no face, move into view" in text for text in written)
    assert any("NO CAL" in text for text in written)


@pytest.mark.parametrize(("yaw", "warned"), [(0.0, False), (-28.0, True)])
def test_a_resting_pose_far_from_straight_ahead_is_warned_about(yaw, warned):
    calibrator = Calibrator(window_seconds=1.0)
    for n in range(40):
        calibrator.update(FrameFeatures(datetime(2026, 1, 1), (3.0, yaw, 0.0), (0.0, 0.0, 1.0), False, 1.0), now_s=n / 30)

    assert calibrator.is_done
    assert ("28 degrees" in calibrator.result.warning()) is warned


def test_dummy_mode_says_that_its_numbers_are_made_up(db, capsys):
    _run(use_dummy=True, max_seconds=0)

    assert "made-up values" in capsys.readouterr().out
    assert len(db.list_sessions()) == 1  # still saved, to show the whole way to the report


@pytest.mark.parametrize("dummy", [False, True])
def test_quiet_hides_only_the_line_for_every_second(db, empty_room, capsys, dummy):
    _run(video_path=empty_room, use_dummy=dummy, max_seconds=0, quiet=False)
    assert "state=" in capsys.readouterr().out

    _run(video_path=empty_room, use_dummy=dummy, max_seconds=0, quiet=True)
    out = capsys.readouterr().out
    assert "state=" not in out
    assert "session_end" in out
