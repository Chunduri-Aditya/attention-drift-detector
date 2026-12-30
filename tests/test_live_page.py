"""What the live page says: while the program learns, and with no session. Its own script runs in Node."""
import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import attention_drift_detector.api as api
from attention_drift_detector.alerts import notifier
from attention_drift_detector.api import stream
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.pipelines import realtime_pipeline

CLIP = str(Path(__file__).resolve().parents[1] / "samples" / "drawn_person.mp4")
PAGE = Path(api.__file__).parent / "static" / "dashboard.html"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="runs the page's script in Node")


def _show(live: dict, sessions: list[dict] = []) -> dict:
    command = ["node", str(Path(__file__).with_name("live_page.mjs")), str(PAGE), json.dumps(live), json.dumps(sessions)]
    return json.loads(subprocess.run(command, capture_output=True, check=True, encoding="utf-8", timeout=30).stdout)


def test_the_live_page_is_told_that_the_program_is_learning(monkeypatch):
    monkeypatch.setattr(stream, "_live", dict(stream._live))
    monkeypatch.setattr(realtime_pipeline, "_start_dashboard_server", lambda **_: None)  # no port is opened
    monkeypatch.setattr(webcam_capture.time, "sleep", lambda _s: None)
    monkeypatch.setattr(notifier, "_SYSTEM", "test")
    answers = []
    real_frames = webcam_capture.WebcamCapture.frames

    def frames(self):
        for frame in real_frames(self):
            answers.append(dict(stream._live))
            yield frame

    monkeypatch.setattr(webcam_capture.WebcamCapture, "frames", frames)

    realtime_pipeline.run_realtime_pipeline(
        video_path=CLIP, calibration_seconds=2, max_seconds=4, serve_dashboard=True, show_preview=False, save_session=False
    )

    after_a_picture = answers[1:]
    assert all(answer["running"] for answer in after_a_picture)
    learning = [answer for answer in after_a_picture if answer["state"] == "learning"]
    labelled = after_a_picture[len(learning):]
    assert learning == after_a_picture[:len(learning)]  # first all of the learning, then the labels
    assert learning[-1]["elapsed_seconds"] == 2
    assert {(answer["focus_ratio"], answer["confidence"]) for answer in learning} == {(None, None)}
    assert {(answer["state"], answer["focus_ratio"]) for answer in labelled} == {("focused", 100.0)}
    assert stream._live["running"] is False


@needs_node
def test_the_live_page_shows_learning_and_no_focus_share_yet():
    shown = _show({"running": True, "session_id": "abcdef123456", "state": "learning", "confidence": None,
                   "focus_ratio": None, "drift_alerts": 0, "elapsed_seconds": 7, "calibrated": False})

    assert shown["status"] == "Live · session abcdef12"
    assert (shown["state"], shown["stateClass"]) == ("LEARNING", "learning")
    assert (shown["focus"], shown["focusClass"]) == ("—", "stat-val")
    assert "%" not in shown["note"]


@needs_node
def test_the_live_page_shows_a_real_0_percent():
    shown = _show({"running": True, "session_id": "abcdef123456", "state": "drifting", "confidence": 0.8,
                   "focus_ratio": 0.0, "drift_alerts": 1, "elapsed_seconds": 40, "calibrated": True})

    assert (shown["state"], shown["focus"], shown["focusClass"]) == ("DRIFTING", "0%", "stat-val poor")
    assert shown["note"] == "Confidence: 80%"


@needs_node
def test_without_a_live_session_the_page_does_not_say_that_nothing_runs():
    shown = _show({"running": False})  # also the answer of `serve` while a session runs in another window

    assert shown["status"] == "No live session here. Start one with: realtime --serve-dashboard"
    assert (shown["state"], shown["stateClass"]) == ("IDLE", "idle")


def _session(days_ago: int, share: float | None = 0.9) -> dict:
    """Around noon on this computer's clock, as /sessions tells it."""
    noon = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=days_ago)
    started = noon.astimezone(timezone.utc).replace(tzinfo=None).isoformat() + "Z"
    return {"session_id": f"{days_ago:08d}-x", "started_at": started, "ended_at": started,
            "focus_ratio": share, "drift_events": 0}


def _day(days_ago: int) -> str:
    return (datetime.now() - timedelta(days=days_ago)).date().isoformat()


@needs_node
def test_the_14_day_chart_leaves_out_older_days():
    shown = _show({"running": False}, [_session(0, None), _session(0), _session(13, 0.0), _session(14), _session(20)])

    assert shown["trend"] == [f"{_day(13)}: 0% focus", f"{_day(0)}: 90% focus"]


@needs_node
def test_the_14_day_chart_counts_every_session_of_these_days():
    shown = _show({"running": False}, [_session(0)] * 60 + [_session(1, 0.5)])

    assert shown["trend"] == [f"{_day(1)}: 50% focus", f"{_day(0)}: 90% focus"]
