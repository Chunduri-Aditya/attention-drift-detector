from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from typing import Final

import numpy as np

from ..alerts.nudge_system import NudgeSystem
from ..alerts.nudge_throttler import NudgeThrottler
from ..common.clock import local_time
from ..common.enums import AttentionState
from ..common.types import AttentionEvent, FrameFeatures
from ..config.settings import settings
from ..session.data_collector import DataCollector
from ..session.session_db import SessionDB
from ..session.session_report import SessionReportGenerator
from ..session.session_tracker import SessionTracker
from ..state_estimation.attention_classifier import AttentionClassifier
from ..state_estimation.calibrator import Calibrator
from ..state_estimation.drift_event_detector import DriftEventDetector
from ..state_estimation.lost_face_rule import LostFaceRule
from ..state_estimation.temporal_smoother import TemporalSmoother

STATUS_COLOR: Final[dict[AttentionState, tuple[int, int, int]]] = {
    AttentionState.FOCUSED: (60, 180, 75),
    AttentionState.DRIFTING: (50, 120, 230),
    AttentionState.ABSENT: (40, 40, 200),
}
CALIB_COLOR: Final[tuple[int, int, int]] = (255, 200, 0)  # amber during calibration
STORE_EVERY: Final[int] = 30  # events (one per second) written to the database in one batch
NO_FACE: Final[str] = "no face, move into view"
NO_FACE_HINT_EVERY_S: Final[float] = 3.0


def _draw_overlay(
    frame: np.ndarray,
    event: AttentionEvent,
    tracker: SessionTracker,
    fps: float,
    calibrator: Calibrator | None,
    elapsed_s: float,
    collecting: bool,
) -> None:
    import cv2

    h, w = frame.shape[:2]

    # ── Calibration phase banner ────────────────────────────────────
    if calibrator is not None and not calibrator.is_done:
        pct = int(calibrator.progress * 100)
        secs = int(calibrator.seconds_remaining) + 1
        bar_w = int(w * calibrator.progress)
        cv2.rectangle(frame, (0, h - 8), (bar_w, h), CALIB_COLOR, -1)
        hint = NO_FACE if event.state == AttentionState.ABSENT else "look at the screen"
        cv2.putText(
            frame,
            f"CALIBRATING {pct}% ({secs}s) - {hint}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, CALIB_COLOR, 2, cv2.LINE_AA,
        )
        return  # skip normal overlay during calibration

    # ── Normal overlay ───────────────────────────────────────────────
    color = STATUS_COLOR[event.state]
    label = event.state.value.upper()

    # Dark background for the state and the stats row
    cv2.rectangle(frame, (10, 8), (450, 80), (20, 20, 20), -1)
    cv2.putText(
        frame, f"{label}  {event.confidence:.2f}",
        (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.82, color, 2, cv2.LINE_AA,
    )

    # Stats row
    m, s = divmod(int(elapsed_s), 60)
    time_str = f"{m:02d}:{s:02d}"
    stats = (
        f"focus {tracker.focus_ratio() * 100:.0f}%   "
        f"alerts {tracker.drift_alerts}   "
        f"fps {fps:.0f}   {time_str}"
    )
    cv2.putText(
        frame, stats,
        (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1, cv2.LINE_AA,
    )

    # Calibration indicator (top-right)
    calib_label = "CAL OK" if (calibrator is not None and calibrator.is_done) else "NO CAL"
    calib_col = (60, 200, 60) if (calibrator is not None and calibrator.is_done) else (120, 120, 120)
    cv2.putText(
        frame, calib_label,
        (w - 110, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, calib_col, 1, cv2.LINE_AA,
    )

    # Data collection indicator
    if collecting:
        cv2.circle(frame, (w - 20, 20), 7, (0, 0, 220), -1)  # red dot


def _start_dashboard_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Boot uvicorn in a daemon thread so the pipeline loop stays in main thread."""
    import threading
    try:
        import uvicorn
    except ImportError:
        print("[dashboard] uvicorn not installed — run: pip install uvicorn")
        return

    config = uvicorn.Config(
        "attention_drift_detector.api.app:app",
        host=host,
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    # Small delay so the server is ready before the first frame
    import time as _time; _time.sleep(1.2)
    print(f"[dashboard] http://{host}:{port}/   (Ctrl+C to stop pipeline)")


def run_realtime_pipeline(
    user_id: str = "default_user",
    max_seconds: int | None = None,
    show_preview: bool | None = None,
    use_dummy: bool = False,
    save_session: bool = True,
    generate_report: bool = True,
    calibrate: bool = True,
    calibration_seconds: float = 30.0,
    collect: bool = False,
    use_ml: bool = False,
    serve_dashboard: bool = False,
    dashboard_port: int = 8765,
    video_path: str | None = None,
    open_report: bool = True,
    quiet: bool = False,
    on_second: Callable[[float, AttentionState], None] | None = None,
) -> None:
    """
    Real-time webcam attention loop.
    No raw frames are written to disk; all frame data is transient in memory.

    Parameters
    ----------
    calibrate:           Run a personal calibration window at session start.
    calibration_seconds: Length of the calibration window (default 30s).
    collect:             Save labeled FrameFeatures to CSV for ML training.
    use_ml:              Use the trained model when one is present; False forces rule-based.
    save_session:        Persist session metadata and events to SQLite.
    generate_report:     Write an HTML report after the session ends.
    serve_dashboard:     Boot the web dashboard in a background thread.
    dashboard_port:      Port for the dashboard server (default 8765).
    video_path:          Watch a recorded clip instead of the camera.
    open_report:         Open the HTML report in the browser when the session ends.
    quiet:               Do not print a line for every second.
    on_second:           For scoring a clip. Gets the clip second and the label, once a second. The clip then
                         plays as fast as it can, and reminders are counted but not sent.
    """
    if serve_dashboard:
        _start_dashboard_server(port=dashboard_port)

    window_frames = int(settings.drift.temporal_window_s * settings.target_fps)
    smoother = TemporalSmoother(window_size=max(1, window_frames), window_s=settings.drift.temporal_window_s)
    classifier = AttentionClassifier(config=settings, use_ml=use_ml)
    drift_detector = DriftEventDetector(
        drift_seconds_threshold=settings.drift.drift_seconds_threshold,
        fps=settings.target_fps,
    )
    lost_face_rule = LostFaceRule(hold_s=settings.drift.lost_looking_down_s)
    nudge_system = NudgeSystem(
        NudgeThrottler(
            cooldown_s=settings.drift.nudge_cooldown_s,
            max_consecutive_nudges=settings.drift.max_consecutive_nudges,
        ),
        silent=on_second is not None,
    )
    tracker = SessionTracker(user_id=user_id)
    calibrator: Calibrator | None = Calibrator(
        window_seconds=calibration_seconds,
        fps=settings.target_fps,
    ) if calibrate and not use_dummy else None

    # The face model first, then the camera or clip, then the session: a model that does not load
    # leaves no open camera, and neither it nor a source that will not open leaves an empty session
    face_mesh = None
    head_pose = None
    gaze = None
    blink = None

    if not use_dummy:
        from ..tracking.blink_detector import BlinkDetector
        from ..tracking.face_mesh_extractor import FaceMeshExtractor
        from ..tracking.gaze_estimator import GazeEstimator
        from ..tracking.head_pose_estimator import HeadPoseEstimator

        face_mesh = FaceMeshExtractor()
        head_pose = HeadPoseEstimator()
        gaze = GazeEstimator()
        blink = BlinkDetector()

    capture = None
    if not use_dummy:
        from ..capture.webcam_capture import WebcamCapture

        capture = WebcamCapture(camera_index=settings.camera_index, video_path=video_path, wait=on_second is None)
        try:
            capture.__enter__()
        except RuntimeError as exc:
            print(exc)
            raise SystemExit(1) from None

    # Storage
    db: SessionDB | None = None
    if save_session:
        db = SessionDB()
        db.create_session(
            session_id=tracker.session_id,
            user_id=user_id,
            started_at=tracker.started_at,
        )

    data_collector: DataCollector | None = None
    if collect and not use_dummy:
        data_collector = DataCollector(session_id=tracker.session_id)
        print(f"[collect] saving training data → {data_collector.path}")

    started_monotonic = time.monotonic()
    last_print = 0.0
    focused_since: float | None = None
    last_hint_s: float | None = None
    preview_enabled = settings.show_preview if show_preview is None else show_preview

    if calibrate and not use_dummy:
        print(f"[calibrate] Sit naturally, look at your screen — {calibration_seconds:.0f}s calibration window starting...")

    # Live state push helper (no-op when dashboard not running)
    def _push_live(event: AttentionEvent, elapsed: float, calibrated: bool, learning: bool = False) -> None:
        if not serve_dashboard:
            return
        try:
            from ..api.stream import update_live_state
            update_live_state(
                session_id=tracker.session_id,
                state="learning" if learning else event.state.value,
                confidence=None if learning else event.confidence,
                focus_ratio=None if learning else tracker.focus_ratio() * 100,
                drift_alerts=tracker.drift_alerts,
                elapsed_seconds=elapsed,
                calibrated=calibrated,
            )
        except Exception:  # noqa: BLE001
            pass

    # One event per second goes to the database, in batches while the session runs,
    # so that a crash or a closed terminal loses little.
    sampled: list[AttentionEvent] = []
    tracking_since: float | None = None
    last_second = -1

    def _record(event: AttentionEvent, now_s: float) -> None:
        nonlocal tracking_since, last_second
        tracker.record_event(event)
        if tracking_since is None:
            tracking_since = now_s
        if int(now_s - tracking_since) == last_second:
            return
        last_second = int(now_s - tracking_since)
        sampled.append(event)
        if on_second is not None:
            on_second(now_s, event.state)
        if db is not None and len(sampled) % STORE_EVERY == 0:
            db.bulk_insert_events(session_id=tracker.session_id, events=sampled[-STORE_EVERY:])

    stopped = False
    try:
        # ── Dummy mode ─────────────────────────────────────────────────────
        if use_dummy:
            print("[dummy] made-up values: a face that never moves. No camera and no face finding are used.")
            while True:
                now = datetime.utcnow()
                now_s = time.monotonic()
                features = FrameFeatures(
                    timestamp=now,
                    head_angles_deg=(0.0, 0.0, 0.0),
                    gaze_vector=(0.0, 0.0, 1.0),
                    blink=False,
                    face_visibility=1.0,
                )
                raw_event = classifier.predict(features)
                event = smoother.push(raw_event, now_s)
                _record(event, now_s)
                elapsed = now_s - started_monotonic
                _push_live(event, elapsed, False)
                time.sleep(1.0 / max(1, settings.target_fps))

                if not quiet and time.monotonic() - last_print >= 1.0:
                    print(
                        f"[{local_time(event.timestamp):%H:%M:%S}] "
                        f"state={event.state.value} conf={event.confidence:.2f} "
                        f"focus_ratio={tracker.focus_ratio() * 100:.1f}%"
                    )
                    last_print = time.monotonic()
                if max_seconds is not None and elapsed >= max_seconds:
                    break

        # ── Live webcam mode ────────────────────────────────────────────────
        else:
            import cv2

            assert capture is not None
            for frame_number, frame in enumerate(capture.frames()):
                frame_start = time.perf_counter()
                now = datetime.utcnow()
                # All decisions below use one clock in seconds. A clip has its own time,
                # so the result does not depend on how fast this computer plays it.
                now_s = time.monotonic() if video_path is None else frame_number / capture.fps
                elapsed = now_s - started_monotonic if video_path is None else now_s

                assert face_mesh is not None
                mesh = face_mesh.extract(frame)
                if mesh.landmarks_px is None:
                    features = FrameFeatures(
                        timestamp=now,
                        head_angles_deg=(0.0, 0.0, 0.0),
                        gaze_vector=(0.0, 0.0, 1.0),
                        blink=False,
                        face_visibility=mesh.face_visibility,
                    )
                else:
                    assert head_pose is not None and gaze is not None and blink is not None
                    pitch, yaw, roll = head_pose.estimate(mesh.landmarks_px, mesh.image_size)
                    gaze_x, gaze_y, gaze_z = gaze.estimate(mesh.landmarks_px, mesh.image_size)
                    blink_flag, _ = blink.detect(mesh.landmarks_px, settings.blink.ear_threshold)
                    features = FrameFeatures(
                        timestamp=now,
                        head_angles_deg=(pitch, yaw, roll),
                        gaze_vector=(gaze_x, gaze_y, gaze_z),
                        blink=blink_flag,
                        face_visibility=mesh.face_visibility,
                    )

                # ── Calibration phase ──────────────────────────────────
                if calibrator is not None and not calibrator.is_done:
                    just_done = calibrator.update(features, now_s)
                    if just_done:
                        classifier.apply_calibration(calibrator.result)
                        print(f"\n[calibrate] {calibrator.result.summary()}\n")
                        if calibrator.result.warning():
                            print(f"[calibrate] {calibrator.result.warning()}\n")
                    # During calibration, still classify but don't track/nudge
                    raw_event = classifier.predict(features)
                    event = smoother.push(raw_event, now_s)
                    _push_live(event, elapsed, False, learning=True)

                    if last_hint_s is None:
                        last_hint_s = now_s
                    elif event.state == AttentionState.ABSENT and now_s - last_hint_s >= NO_FACE_HINT_EVERY_S:
                        print(f"[calibrate] {NO_FACE}")
                        last_hint_s = now_s

                    if preview_enabled:
                        _draw_overlay(frame, event, tracker, 0.0, calibrator, elapsed, collect)
                        cv2.imshow("Attention Drift Detector", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    if max_seconds is not None and elapsed >= max_seconds:
                        break
                    if calibrator.gave_up:
                        print(
                            f"\n[calibrate] gave up: in {2 * calibration_seconds:.0f} seconds your face was seen for "
                            f"{calibrator.progress * calibration_seconds:.0f} of the {calibration_seconds:.0f} seconds "
                            "it needs. Going on with the standard limits.\n"
                        )
                        calibrator = None
                    continue

                # ── Normal tracking phase ─────────────────────────────
                raw_event = classifier.predict(features)
                looks_down = None if mesh.landmarks_px is None else classifier.looks_down(features)
                raw_event = lost_face_rule.apply(raw_event, looks_down, now_s)
                event = smoother.push(raw_event, now_s)
                _record(event, now_s)

                # Without a face the values are empty, so only "absent" is worth learning from
                if data_collector is not None and (mesh.landmarks_px is not None or event.state == AttentionState.ABSENT):
                    data_collector.record(features, event)

                _push_live(event, elapsed, calibrator is not None and calibrator.is_done)

                if event.state != AttentionState.FOCUSED:
                    focused_since = None
                elif focused_since is None:
                    focused_since = now_s
                elif now_s - focused_since >= settings.drift.recovery_seconds:
                    nudge_system.on_recovery()

                if drift_detector.update(event, now_s):
                    alert, _ = nudge_system.maybe_nudge(session_id=tracker.session_id, now_s=now_s)
                    if alert is not None:
                        tracker.record_drift_alert()
                    else:  # still in the quiet time: ask again until it ends or the drift does
                        drift_detector.rearm()

                frame_elapsed = max(1e-6, time.perf_counter() - frame_start)
                fps = 1.0 / frame_elapsed

                if not quiet and time.monotonic() - last_print >= 1.0:
                    print(
                        f"[{local_time(event.timestamp):%H:%M:%S}] "
                        f"state={event.state.value} conf={event.confidence:.2f} "
                        f"focus_ratio={tracker.focus_ratio() * 100:.1f}%"
                    )
                    last_print = time.monotonic()

                if preview_enabled:
                    _draw_overlay(frame, event, tracker, fps, calibrator, elapsed, collect)
                    cv2.imshow("Attention Drift Detector", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if max_seconds is not None and elapsed >= max_seconds:
                    break

    except KeyboardInterrupt:
        stopped = True

    # ── Cleanup, also after an error ────────────────────────────────────
    finally:
        if capture is not None:
            capture.release()
        if data_collector is not None:
            path = data_collector.close()
            print(f"[collect] {data_collector.rows_written} rows saved → {path}")

        # Stopped while still learning: no label came, and that is not the same as 0% focus
        focus_ratio = tracker.focus_ratio() if sampled else None
        if db is not None:
            # Ctrl+C can land in the middle of a batch, so ask the database what it has.
            already = len(db.get_events(tracker.session_id))
            db.bulk_insert_events(session_id=tracker.session_id, events=sampled[already:])
            db.end_session(
                session_id=tracker.session_id,
                ended_at=datetime.utcnow(),
                focus_ratio=focus_ratio,
                drift_events=tracker.drift_alerts,
            )

        if serve_dashboard:
            try:
                from ..api.stream import clear_live_state
                clear_live_state()
            except Exception:  # noqa: BLE001
                pass

        if face_mesh is not None:
            face_mesh.close()
        if preview_enabled:
            import cv2
            cv2.destroyAllWindows()

    if stopped:
        print("\nstopped, session saved" if db is not None else "\nstopped")

    print(
        f"\nsession_end  id={tracker.session_id[:8]}  "
        f"focus={'—' if focus_ratio is None else f'{focus_ratio * 100:.1f}%'}  "
        f"alerts={tracker.drift_alerts}  "
        f"calibrated={'yes' if calibrator and calibrator.is_done else 'no'}"
    )

    if db is not None and not sampled:
        print("No label was recorded, so there is no report, and the trends leave this session out.")
    if db is not None and generate_report and sampled:
        session_record = db.get_session(tracker.session_id)
        if session_record is not None:
            report_gen = SessionReportGenerator()
            report_path = report_gen.generate(
                session=session_record,
                events=sampled,
                auto_open=open_report,
            )
            print(f"report saved → {report_path}")
