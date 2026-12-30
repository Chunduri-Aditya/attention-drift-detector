# Attention Drift Detector

A local webcam tool for study and deep work sessions. It reads head pose and gaze, labels each frame focused, drifting or absent, and sends a notification after 5 seconds of drift. Each session goes to a local SQLite file and an HTML report.

**How:** MediaPipe's face landmark model (478 landmarks), run on your machine by OpenCV, and fixed rules, with optional calibration per user. The `mediapipe` package is not used. No trained attention model ships.

**Limits:** No accuracy was measured on real people, and this version has not been run with a live camera. The numbers below come from one computer drawn person.

**State:** built 03/2026 to 09/2026, reworked in 12/2026. 213 tests passed on a Mac on 2026-12-27, run by hand ([output](docs/showcase/evidence/27-tests.txt)). The CI file has a step for the tests, but no CI result is recorded here.

Try it without a camera (Python 3.11 or 3.12):

```bash
git clone https://github.com/Chunduri-Aditya/attention-drift-detector.git && cd attention-drift-detector
bash scripts/demo.sh
```

The first run installs what it needs, which takes an internet connection. The demo plays a clip of a computer drawn person through the real detector and compares the labels with the script of the clip. They agree in 34 of 40 seconds, and one reminder comes ([output](docs/showcase/evidence/28-demo.txt)). Always saying focused would agree in 25 of 40. This tests the tool. It is not a result about people. [docs/showcase/index.html](docs/showcase/index.html) shows the clip and lists what the program catches and misses on the drawing ([output](docs/showcase/evidence/15-blind-spots.txt)).

**What is stored:** From reading the code, no frame is written to disk. SQLite holds the user id you pass, times, state labels, confidence values and session totals. With `--collect`, head angles and gaze values also go to a CSV file.

---

## What it detects

| State | Meaning |
|---|---|
| **Focused** | Head towards the screen, eyes not in the left or right corner |
| **Drifting** | Head turned or tilted past the limit, or eyes in the left or right corner. Also: face lost while looking far down, for up to 60 seconds |
| **Absent** | Face not visible in frame, in every other case |

Detection uses MediaPipe's face landmark model (478 landmarks), run by OpenCV → head pose via solvePnP → iris-based gaze estimation → rule-based classifier with temporal smoothing over a 1-second sliding window. After 5 continuous seconds of drift it sends a notification on macOS and Linux, and prints a line with a beep in the terminal on Windows. Times are measured in seconds, not in frames: the drawn clip at 15 frames per second gives the same 34 of 40 seconds and one reminder ([output](docs/showcase/evidence/13-slow-camera.txt)).

Eyes that only move up or down are not recognised: on the drawn face they hardly change the measured value ([output](docs/showcase/evidence/09-gaze.txt)).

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

This version has not been run with a live camera yet. The demo plays a clip in its place.

```bash
python -m attention_drift_detector.cli.main realtime --user-id yourname
```

A window opens showing your face with a live overlay: attention state, focus ratio, and drift alert count. Press **`q`** in the window or `Ctrl+C` in the terminal to end the session.

When you quit, two things happen automatically:
- Session is saved to `sessions/attention_sessions.db`
- An HTML report opens in your browser from `reports/`

Both folders sit in the project folder. A copy installed without `-e` uses `~/.attention-drift-detector` instead, and `ATTENTION_DATA_DIR` sets any other place.

---

## CLI reference

After the install, `attention-drift-detector` is a command of its own. Without it, `python -m attention_drift_detector.cli.main` does the same.

```
attention-drift-detector realtime     Watch, label, remind, write a report
  --user-id TEXT           Local namespace for your sessions (default: default_user)
  --max-seconds INT        Auto-stop after N seconds (useful for testing)
  --no-preview             Disable the OpenCV overlay window (headless mode)
  --dummy                  Fixed synthetic values, no webcam and no face model
  --no-calibrate           Skip the personal calibration window (use static thresholds)
  --calibration-seconds F  Length of the calibration window (default: 30)
  --collect                Save labeled FrameFeatures to CSV for ML training
  --use-ml                 Opt into the trained model when one is present (default: rule-based)
  --serve-dashboard        Boot the live web dashboard in the background
  --dashboard-port INT     Port for the live web dashboard (default: 8765)
  --video FILE             Watch a recorded clip instead of the webcam
  --no-open                Do not open the HTML report in the browser at the end
  --quiet                  Hide the line for every second, print only reminders and the end

attention-drift-detector sessions     List past sessions, or delete one
  --user-id TEXT           Only this user
  --limit INT              How many to show (default: 20)
  --delete ID              Delete one session with its report pages and training files
  --yes                    With --delete: do not ask first

attention-drift-detector analytics    Trends over all sessions, in the terminal and as a page
  --user-id TEXT           Only this user
  --open                   Open the page in the browser
  --no-report              Print the summary only, write no page

attention-drift-detector train        Train the optional model from --collect files
  --csv PATH               A CSV file or a folder of them (required)
  --model-out PATH         Where to save the model (default: models_store/attention_model.joblib)

attention-drift-detector score        Compare the labels for a recording with your own marks
  --marks FILE             CSV with the header start,end,state (required)
  --video CLIP             The recording that was marked (required)
  --calibration-seconds F  Length of the calibration at its start (default: 30)
  --no-calibrate           Use static thresholds

attention-drift-detector serve        Local web page and REST API
  --host HOST              Any other than the default opens it to your network (default: 127.0.0.1)
  --port INT               (default: 8765)
  --reload                 Reload on code changes, for development
```

---

## Classifier

The shipped and tested classifier is **rule-based**: face-visibility gate, then
drift votes across head yaw/pitch and gaze offset, with an optional 30-second
personal calibration window that recentres the thresholds on your neutral pose.
This is the default, and `tests/test_attention_classifier.py` covers it with 17 tests.
Calibration counts only time with a visible face. Without one it gives up after twice
its length and goes on with the standard limits.

A trained-model path also exists (`--use-ml`): `models/trainer.py` fits a
RandomForest / MLP on `--collect`ed CSV data, `models/mlp_classifier.py` serves
it. It is **opt-in, and nobody has measured whether it is any better** — no
model ships in the repo (`models_store/` is Git ignored). Training files and
models carry a number for the way head and eyes are measured. Older ones are
refused. With an older or damaged model, `--use-ml` says why and uses the rules.
Treat it as wiring, not a result.
Install its deps with `pip install -e '.[ml]'`.

---

## Checking it against your own marks

Nobody has measured yet how often the labels are right for a real person. This is how to do it: record yourself with any camera app, watch the recording, and write down when you were focused, drifting or absent, in seconds.

```
start,end,state
0,95,focused
95,110,drifting
```

```bash
attention-drift-detector score --marks marks.csv --video recording.mp4
```

It prints how often the program gave the same label, for each state, and how far you would get by always giving the most common one. On the drawn clip, whose marks come with the project, that is 34 of 40 seconds against 25 ([output](docs/showcase/evidence/19-score.txt)). That is a test of the tool, not a result about people. Nothing is stored, and the recording is only read.

---

## Running the tests

```bash
pip install -e '.[dev,ml]'
python -m pytest tests/ -v
```

Without the `ml` part, four tests of the optional training path fail, because they train a small model. Five tests of the live page run its script in Node.js, and are skipped on a computer without it.

213 tests across 23 modules, in one to two minutes ([output](docs/showcase/evidence/27-tests.txt)). No webcam or network required.

```
tests/test_attention_classifier.py    (17 tests)
tests/test_nudge_throttler.py         (9 tests)
tests/test_session_tracker.py         (10 tests)
tests/test_drift_event_detector.py    (8 tests)
tests/test_temporal_smoother.py       (8 tests)
tests/test_head_pose_estimator.py     (8 tests)
tests/test_reports_and_dashboard.py   (2 tests)
tests/test_history_pages.py           (11 tests, trends page and live page: odd names, no sessions, no internet)
tests/test_live_page.py               (6 tests, the live page while learning, without a session, its 14 days)
tests/test_privacy.py                 (28 tests, what is stored, deleting, the local server)
tests/test_sample_clip.py             (1 test, the whole pipeline on the sample clip)
tests/test_demo.py                    (6 tests, the demo judges itself)
tests/test_blind_spots.py             (2 tests, one quick case of the blind spot script)
tests/test_pipeline_robustness.py     (18 tests, stopping, crashing, no camera, no face)
tests/test_reminders.py               (8 tests, when reminders come)
tests/test_seconds_not_frames.py      (10 tests, slow and fast cameras)
tests/test_gaze.py                    (11 tests, eyes only)
tests/test_phone_in_lap.py            (6 tests, face lost while looking down)
tests/test_training.py                (13 tests, from --collect to --use-ml, on made-up numbers)
tests/test_scoring.py                 (9 tests, labels against hand made marks)
tests/test_local_time.py              (6 tests, stored in UTC, shown in local time)
tests/test_install.py                 (3 tests, an installed copy has all its parts)
tests/test_other_systems.py           (13 tests, Windows output, a wrong Python, the setup)
```

---

## Session reports

After every session, an HTML report is generated in `reports/`. It contains:

- **Attention timeline** — state color-coded over the full session (green = focused, blue = drifting, red = absent)
- **State distribution** — bar chart showing % time in each state
- **Key stats** — total duration, focus %, longest focus streak, drift alert count

Reports open in your browser. The charts are drawn as SVG inside the page, which loads nothing from the internet. Times are those of your computer's clock. The file names use UTC.

---

## Local REST API

A FastAPI server exposes your session history over localhost. Useful for reading your attention data from other programs on your computer. Web pages from other addresses can not read it.

```bash
python -m attention_drift_detector.cli.main serve
```

| Endpoint | Description |
|---|---|
| `GET /sessions` | List all sessions |
| `GET /sessions/{id}` | Session metadata |
| `GET /sessions/{id}/events` | Stored labels, one for every second |
| `GET /sessions/{id}/report` | Generate and return HTML report. A session without labels has none, and gets a 404 that says so |
| `DELETE /sessions/{id}` | Delete the session, its report pages and its training files |

Times are in UTC and end with a `Z`.

The web page at `http://127.0.0.1:8765/` lists your past sessions. What is happening right now shows there only for a session started with `realtime --serve-dashboard`. While that session is still learning how you sit, the page says LEARNING. `serve` alone does not see a session that runs in another window. The page loads nothing from the internet. The lists of endpoints at `/docs` and `/redoc` are FastAPI's own pages, and those two load their viewer from the internet.

---

## Project structure

```
attention_drift_detector/
  capture/          # OpenCV webcam loop
  tracking/         # Face mesh, head pose, gaze, blink detection
  state_estimation/ # Classifier, temporal smoother, drift detector
  alerts/           # Nudge system, OS notifications, throttler
  session/          # SessionTracker, SQLite DB, deleting, HTML report, trends page, scoring
  pipelines/        # Main realtime loop
  models/           # Optional trained model: trainer and classifier
  api/              # FastAPI app, session routes, live web page
  cli/              # The commands
  config/           # All thresholds and settings in one place
  common/           # Shared types and enums
tests/              # 213 pytest tests
samples/            # Drawn sample clip, the script that draws it, the demo's narrator and judge
scripts/            # demo.sh, bootstrap.py (setup), smoke_test.py
docs/showcase/      # Demo page, blind spot script, and the output behind every number
reports/            # Generated HTML session reports
sessions/           # SQLite database (attention_sessions.db)
```

---

## Privacy, from reading the code

No test checks that no frame is written. A script listed the files that one session with `--collect` left: the report, the database and the training CSV ([output](docs/showcase/evidence/18-privacy.txt)). `tests/test_privacy.py` covers deleting and the local server.

- **No video file**: each frame is processed in memory
- **No raw frames on disk**: only the user id, times, labels and scores are stored. With `--collect`, head angles and gaze values also go to a CSV file
- **Local only**: the SQLite database lives on your machine. The local server answers only this computer, and refuses websites that try to reach it through your browser. `serve --host` opens it to your network, without a password, and says so
- **Delete**: `sessions --delete ID` asks first, then removes a session from the database together with its report pages and training files. `DELETE /sessions/{id}` does the same without asking. Trends pages made earlier (`analytics_*.html`) can still name the short id and its focus share
- **Stop anytime**: quit with `q` or `Ctrl+C` at any point; partial sessions are saved. One that ends while the program is still learning how you sit has no label yet, so it gets no report, the list of sessions shows a dash in place of a focus share, and the trends leave it out. If the program is killed by force, the labels stored so far (a batch every 30 seconds) stay, without an end time or a report ([output](docs/showcase/evidence/20-stopped-sessions.txt))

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
| `drift.recovery_seconds` | 60s | Unbroken focus after which the "take a break" count starts again |
| `drift.lost_looking_down_s` | 60s | Face lost while looking far down: this long "drifting", then "absent" |
| `drift.temporal_window_s` | 1.0s | Smoothing window |
| `gaze.x` | 0.11 | Max sideways offset of the iris, as a share of the eye's width (set on a drawing) |
| `gaze.y` | 0.26 | The same up and down; out of reach on the drawing, so in practice not used |
| `blink.ear_threshold` | 0.25 | Eye aspect ratio threshold for blink |

The limits for the head in this table count only without calibration. With it, which is the default, the program sets its own limits from how still you sat while it learned: 10 to 40 degrees to the side, 10 to 35 up, 10 to 45 down. For the eyes, the table gives the narrowest limit. Someone who sits very still gets the narrowest ones, as the drawn person in the demo does ([output](docs/showcase/evidence/28-demo.txt)).

---

## Compatibility note

The `mediapipe` package is not used, so its version does not matter. A string search
found the address of a Google logging service in the library of its releases 0.10.35,
1.0.1 and 1.1.0, and not in five older ones. That shows the address is there, not what
is sent ([output](docs/showcase/evidence/08-usage-reporter.txt)). The model file ships with this project
(`attention_drift_detector/tracking/face_landmarker.task`) and OpenCV runs it. On 88
drawn poses and one portrait, its points are 0.9 % of the face width away from those of
the package, on average ([output](docs/showcase/evidence/07-face-finder-vs-mediapipe.txt)).

The face model and the face shape in `samples/` are Google's files, unchanged, under the Apache License 2.0: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

NumPy must be < 2.0, the version this project is tested with. It has no ready-made
package for Python 3.13 or newer, so use Python 3.11 or 3.12.

---

## What's next

The trained-model path is scaffolded end to end — `--collect` writes labeled
`FrameFeatures` CSVs, `models/trainer.py` fits and cross-validates a
RandomForest / MLP, `models/mlp_classifier.py` serves it behind `--use-ml`, and
the pipeline swaps classifiers without any other change. What it still needs to
become a real result rather than wiring:

1. Labels written by a person. `--collect` saves the labels of the rules, so a model
   trained on them can only copy the rules, however high its score is. The data should
   also cover varied lighting, users and genuine drift, not one sitting
2. A held-out evaluation of the trained model against the rule-based baseline on
   that data, reported per state

### Not checked yet

- This version has not been run with a live camera, and its pop-up has not been seen on a screen.
- The limits for eyes and head were tried on the drawn face only. They may be too tight on a large screen.
- Windows and Linux have not been run. On Windows there is no pop-up, only a line in the terminal.
- The first setup on a new computer has not been run with this version.
- The demo page, the live web page and the trends page were checked by scripts, not looked at in a browser.
- When a session ends, the live web page can keep showing its last label, for example FOCUSED. Only the small line at the top then says that the server is not reachable ([output](docs/showcase/evidence/final-check1-tests.txt)).

## How this was built

Built with AI coding agents as a supporting tool. The architecture, the thinking and the planning are mine.
