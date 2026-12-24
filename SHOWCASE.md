# Attention Drift Detector — showcase

One-paragraph version, a demo that needs no webcam, and an honest read on what is and is not finished.

## What it is

A local webcam tool for deep work sessions. It reads head pose (solvePnP over MediaPipe Face Mesh, 478 landmarks) and iris-based gaze, classifies each frame as focused / drifting / absent with a 1-second temporal smoother, fires an OS notification after 5 continuous seconds of drift, and writes an HTML report at session end.

From reading the code, no frame is written to disk. SQLite holds the user id you pass, times, state labels, confidence values and session totals. With `--collect`, head angles and gaze values also go to a CSV file.

The design commitment: **rule-based classification over a trained model.** The classifier is a face-visibility gate plus drift votes across yaw, pitch, and gaze offset, with an optional 30-second calibration window that recentres the thresholds on your neutral pose. It is transparent and needs no training data. 17 of the 52 tests cover it. The others cover the smoother, the drift detector, the throttler and the session tracker.

## Demo (no webcam, no MediaPipe)

```bash
cd attention-drift-detector
pip install -e '.[dev]'

# synthetic values: classify, store the session, write a report
python -m attention_drift_detector.cli.main realtime --dummy --max-seconds 10 --no-preview --no-calibrate
# → reports/session_<id>_<timestamp>.html opens in the browser

# session history over localhost
uvicorn attention_drift_detector.api.app:app --port 8765   # docs at /docs
```

Live with a webcam: `python -m attention_drift_detector.cli.main realtime --user-id you` (press `q` to end). This mode needs MediaPipe 0.10.13 (`pip install 'mediapipe==0.10.13'`). It does not start with 1.0.1, which a fresh install gets.

## Tests

```bash
python -m pytest tests/ -v
```

Last run 2026-09-08: **52 passed** in 0.1 s. No webcam, no network.

| File | Tests | Covers |
|---|---|---|
| `test_attention_classifier.py` | 17 | rule-based state logic on every drift axis, confidence scaling, absent gate |
| `test_session_tracker.py` | 10 | session lifecycle, focus ratio, SQLite persistence |
| `test_nudge_throttler.py` | 9 | nudge cooldown, max-consecutive cap |
| `test_drift_event_detector.py` | 8 | sustained-drift threshold, event boundaries |
| `test_temporal_smoother.py` | 8 | sliding-window majority vote |

## Done

- Real-time capture → face mesh → head pose → gaze → rule-based classify → temporal smooth → drift detect → nudge → HTML report, end to end
- Dummy-frame mode as a first-class entry point (CI-friendly, no camera)
- Personal calibration: 30 s window, per-user threshold recentring, hot-swapped mid-session
- Local FastAPI over session history (`/sessions`, `/events`, `/report`, `DELETE` from SQLite)
- Live web dashboard (`--serve-dashboard`) and a `train` CLI + RandomForest/MLP trainer scaffold
- No frame is written to disk, from reading the code. No test checks this.

## Known gaps

- **The trained-model path (`--use-ml`) is wiring, not a result.** `models/mlp_classifier.py`'s `predict()` had been written against feature attributes that `FrameFeatures` does not expose — it had never run. That is fixed now (it builds the vector from `head_angles_deg` / `gaze_vector` in the model's `feature_cols` order) and `--use-ml` runs end to end, but: no model ships in the repo (`models_store/` is Git ignored), and the one on this machine was trained on 1732 self-collected samples in a single sitting with no held-out evaluation against the rule-based baseline. On synthetic input it disagrees with the rule-based classifier in ways that suggest the training distribution was narrow. Its score measured agreement with the rule labels, so I do not report it. Rule-based is the supported classifier.
- The model on my machine, which is not in the repo, was pickled with scikit-learn 1.7.2. Loading it under a newer version prints an `InconsistentVersionWarning`. It only affects `--use-ml`.
- The CI file runs a smoke script, not the tests. The tests are run by hand.
- Live webcam accuracy has not been measured against ground truth; the numbers in a report are the classifier's own labels, not validated against a human rater.
- The commit record shows two commits in March 2026 and four in September 2026.

## Layout

Branch `main` · <https://github.com/Chunduri-Aditya/attention-drift-detector>
