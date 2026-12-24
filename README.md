# Attention Drift Detector

A local webcam tool for study and deep work sessions. It reads head pose and gaze, labels each frame focused, drifting or absent, and sends a notification after 5 seconds of drift. Each session goes to a local SQLite file and an HTML report.

**How:** MediaPipe Face Mesh (478 landmarks), OpenCV and fixed rules, with optional calibration per user. No trained model ships.

**Limits:** No accuracy was measured. The live webcam mode does not start with MediaPipe 1.0.1, which a fresh install gets. It needs 0.10.13. The dummy mode runs without a camera.

**State:** built 03/2026 to 09/2026. 52 test functions, run by hand. The CI file runs only a smoke script.

Try it without a camera (Python 3.11 or newer):

```bash
git clone https://github.com/Chunduri-Aditya/attention-drift-detector.git && cd attention-drift-detector
pip install -e .
python -m attention_drift_detector.cli.main realtime --dummy --max-seconds 10
```

**What is stored:** From reading the code, no frame is written to disk. SQLite holds the user id you pass, times, state labels, confidence values and session totals. With `--collect`, head angles and gaze values also go to a CSV file.

---

## What it detects

| State | Meaning |
|---|---|
| **Focused** | Head and gaze centered on screen |
| **Drifting** | Head turned, looking away, or gaze offset |
| **Absent** | Face not visible in frame |

Detection uses MediaPipe Face Mesh (478 landmarks) → head pose via solvePnP → iris-based gaze estimation → rule-based classifier with temporal smoothing over a 1-second sliding window. After 150 drifting frames in a row (5 seconds at 30 frames per second) it sends a notification on macOS and Linux, and prints to the terminal on Windows.

---

## Quick start

### 1. Install

```bash
cd attention-drift-detector
pip install -e .
```

### 2. Test without a webcam (dummy mode)

Runs the classifier, the smoother, the session store and the report on fixed synthetic values, with no camera. It does not test face tracking, drift detection or notifications.

```bash
python -m attention_drift_detector.cli.main realtime --dummy --max-seconds 10
```

### 3. Run live with your webcam

This mode needs MediaPipe 0.10.13. It does not start with 1.0.1, which a fresh install gets.

```bash
pip install 'mediapipe==0.10.13'
python -m attention_drift_detector.cli.main realtime --user-id yourname
```

A window opens showing your face with a live overlay: attention state, focus ratio, and drift alert count. Press **`q`** to end the session.

When you quit, two things happen automatically:
- Session is saved to `sessions/attention_sessions.db`
- An HTML report opens in your browser from `reports/`

---

## CLI reference

```bash
python -m attention_drift_detector.cli.main realtime [OPTIONS]

Options:
  --user-id TEXT           Local namespace for your sessions (default: default_user)
  --max-seconds INT        Auto-stop after N seconds (useful for testing)
  --no-preview             Disable the OpenCV overlay window (headless mode)
  --dummy                  Fixed synthetic values, no webcam or MediaPipe required
  --no-calibrate           Skip the personal calibration window (use static thresholds)
  --calibration-seconds F  Length of the calibration window (default: 30)
  --collect                Save labeled FrameFeatures to CSV for ML training
  --use-ml                 Opt into the trained model when one is present (default: rule-based)
  --serve-dashboard        Boot the live web dashboard in the background
```

---

## Classifier

The shipped and tested classifier is **rule-based**: face-visibility gate, then
drift votes across head yaw/pitch and gaze offset, with an optional 30-second
personal calibration window that recentres the thresholds on your neutral pose.
This is the default. 17 of the 52 tests cover it. The others cover the smoother,
the drift detector, the throttler and the session tracker.

A trained-model path also exists (`--use-ml`): `models/trainer.py` fits a
RandomForest / MLP on `--collect`ed CSV data, `models/mlp_classifier.py` serves
it. It is **opt-in and unverified against the current feature extractor** — no
model ships in the repo (`models_store/` is Git ignored), and `--use-ml` falls
back to rule-based when no model is present. Treat it as wiring, not a result.
Install its deps with `pip install -e '.[ml]'`.

---

## Running the tests

```bash
pip install -e '.[dev]'
python -m pytest tests/ -v
```

52 tests across 5 modules — runs in under 1 second. No webcam or network required.

```
tests/test_attention_classifier.py    (17 tests)
tests/test_nudge_throttler.py         (9 tests)
tests/test_session_tracker.py         (10 tests)
tests/test_drift_event_detector.py    (8 tests)
tests/test_temporal_smoother.py       (8 tests)
```

---

## Session reports

After every session, an HTML report is generated in `reports/`. It contains:

- **Attention timeline** — state color-coded over the full session (green = focused, blue = drifting, red = absent)
- **State distribution** — bar chart showing % time in each state
- **Key stats** — total duration, focus %, longest focus streak, drift alert count

Reports open in your browser. The charts load the Plotly script from cdn.plot.ly, so they need a network connection.

---

## Local REST API

A FastAPI server exposes your session history over localhost. Useful for reading your attention data from other tools (VS Code extensions, Obsidian plugins, dashboards).

```bash
uvicorn attention_drift_detector.api.app:app --host 127.0.0.1 --port 8765
```

| Endpoint | Description |
|---|---|
| `GET /sessions` | List all sessions |
| `GET /sessions/{id}` | Session metadata |
| `GET /sessions/{id}/events` | Stored events, one for every 30 frames |
| `GET /sessions/{id}/report` | Generate and return HTML report |
| `DELETE /sessions/{id}` | Delete the session from SQLite |

Interactive docs at `http://127.0.0.1:8765/docs`.

---

## Project structure

```
attention_drift_detector/
  capture/          # OpenCV webcam loop
  tracking/         # Face mesh, head pose, gaze, blink detection
  state_estimation/ # Classifier, temporal smoother, drift detector
  alerts/           # Nudge system, OS notifications, throttler
  session/          # SessionTracker, SQLite DB, HTML report generator
  pipelines/        # Main realtime loop
  api/              # FastAPI app and session routes
  config/           # All thresholds and settings in one place
  common/           # Shared types and enums
tests/              # 52 pytest-compatible unit tests
reports/            # Generated HTML session reports
sessions/           # SQLite database (attention_sessions.db)
```

---

## Privacy, from reading the code

No test checks these points.

- **No video file**: each frame is processed in memory
- **No raw frames on disk**: only the user id, labels, times and numbers are stored
- **Local only** — SQLite database lives entirely on your machine
- **Delete**: `DELETE /sessions/{id}` removes the session from SQLite. The HTML report in `reports/` and any training CSV in `sessions/` stay until you delete them.
- **Pause anytime** — quit with `q` at any point; partial sessions are saved cleanly

---

## Configuration

All thresholds are in `attention_drift_detector/config/settings.py`. Key defaults:

| Setting | Default | Meaning |
|---|---|---|
| `head_pose.yaw_deg` | 25° | Max sideways head turn before drift |
| `head_pose.pitch_up_deg` | 20° | Max upward head tilt |
| `head_pose.pitch_down_deg` | -30° | Max downward head tilt (phone check) |
| `drift.drift_seconds_threshold` | 5s | Sustained drift before nudge fires |
| `drift.nudge_cooldown_s` | 180s | Minimum time between nudges (3 min) |
| `drift.temporal_window_s` | 1.0s | Smoothing window (30 frames @ 30fps) |
| `blink.ear_threshold` | 0.25 | Eye aspect ratio threshold for blink |

---

## Compatibility note

The live mode requires MediaPipe 0.10.13. The dummy mode does not load MediaPipe. If you hit a FaceMesh import error, confirm your version:

```bash
python -c "import mediapipe; print(mediapipe.__version__)"
```

NumPy must be < 2.0 (MediaPipe constraint):

```bash
pip install "numpy<2.0"
```

---

## What's next

The trained-model path is scaffolded end to end — `--collect` writes labeled
`FrameFeatures` CSVs, `models/trainer.py` fits and cross-validates a
RandomForest / MLP, `models/mlp_classifier.py` serves it behind `--use-ml`, and
the pipeline swaps classifiers without any other change. What it still needs to
become a real result rather than wiring:

1. A labeled dataset collected across varied lighting, users, and genuine drift —
   not one sitting
2. A held-out evaluation of the trained model against the rule-based baseline on
   that data, reported per state
3. Pinning the model's feature contract to the extractor so a schema change can't
   silently invalidate a saved model

## How this was built

Built with AI coding agents as a supporting tool. The architecture, the thinking and the planning are mine.
