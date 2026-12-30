# Attention Drift Detector — showcase

One-paragraph version, a demo that needs no webcam, and an honest read on what is and is not finished. For a plain explanation see [README.md](README.md), for a page with pictures and measured limits see [docs/showcase/index.html](docs/showcase/index.html).

## What it is

A local webcam tool for deep work sessions. It reads head pose (solvePnP over MediaPipe's face landmark model, 478 landmarks, run by OpenCV without the `mediapipe` package) and iris-based gaze, classifies each frame as focused / drifting / absent with a 1-second temporal smoother, sends a reminder after 5 continuous seconds of drift (a notification on macOS and Linux, a terminal line on Windows), and writes an HTML report at session end.

From reading the code, no frame is written to disk. SQLite holds the user id you pass, times, state labels, confidence values and session totals. With `--collect`, head angles and gaze values also go to a CSV file.

The design commitment: **rule-based classification over a trained model.** The classifier is a face-visibility gate plus drift votes across yaw, pitch, and gaze offset, with an optional 30-second calibration window that recentres the thresholds on your neutral pose. It is transparent and needs no training data. 17 of the 213 tests cover it directly.

## Demo (no webcam)

```bash
cd attention-drift-detector

# a drawn person through the real detector, ends with DEMO_OK
bash scripts/demo.sh

# from here on inside the project's own Python: source .venv/bin/activate
# fixed synthetic values: classify, store the session, write a report
python -m attention_drift_detector.cli.main realtime --dummy --max-seconds 10 --no-preview --no-calibrate
# → reports/session_<id>_<timestamp>.html opens in the browser

# past sessions, as a page at http://127.0.0.1:8765/
# (the current state shows there only for a session started with: realtime --serve-dashboard)
python -m attention_drift_detector.cli.main serve
```

Live with a webcam: `python -m attention_drift_detector.cli.main realtime --user-id you` (press `q` to end). This version has not been run with a live camera yet.

## Tests

```bash
python -m pytest tests/ -v
```

Last run 2026-12-27: **213 passed** in 80 seconds ([output](docs/showcase/evidence/27-tests.txt)). No webcam, no network. The list by file is in the README.

## Done

- Real-time capture → face mesh → head pose → gaze → rule-based classify → temporal smooth → drift detect → nudge → HTML report, end to end
- Dummy-frame mode as a first-class entry point (CI-friendly, no camera)
- Personal calibration: 30 s window, per-user threshold recentring, hot-swapped mid-session
- Local FastAPI over session history (`/sessions`, `/events`, `/report`, `DELETE` with report and training files), answers this computer only
- Live web dashboard (`--serve-dashboard`) and a `train` CLI + RandomForest/MLP trainer scaffold
- No frame is written to disk, from reading the code. No test checks this.
- Charts and reports load nothing from the internet (`tests/test_history_pages.py`, `tests/test_reports_and_dashboard.py`)
- Limits measured on a drawn face, misses included ([output](docs/showcase/evidence/15-blind-spots.txt))
- A `score` command that compares the labels for a recording with marks made by a person

## Known gaps

- **The trained-model path (`--use-ml`) is wiring, not a result.** `models/mlp_classifier.py`'s `predict()` had been written against feature attributes that `FrameFeatures` does not expose — it had never run. That is fixed now (it builds the vector from `head_angles_deg` / `gaze_vector` in the model's `feature_cols` order) and `--use-ml` runs end to end, but: no model ships in the repo (`models_store/` is Git ignored), and the one on this machine was trained on 1732 self-collected samples in a single sitting with no held-out evaluation against the rule-based baseline. On synthetic input it disagrees with the rule-based classifier in ways that suggest the training distribution was narrow. Its score measured agreement with the rule labels, so I do not report it. Rule-based is the supported classifier.
- The model on my machine, which is not in the repo, was trained before the head angles were fixed. `--use-ml` now refuses such a model, says why, and uses the rules.
- The CI file has a step for the tests on macOS and Windows, but no CI result is recorded here. The tests were run by hand on a Mac.
- This version has not been run with a live webcam. Live webcam accuracy has not been measured against ground truth; the numbers in a report are the classifier's own labels, not validated against a human rater. The `score` command is ready for that comparison, the recordings and marks are missing.

## Layout

Branch `main` · <https://github.com/Chunduri-Aditya/attention-drift-detector>
