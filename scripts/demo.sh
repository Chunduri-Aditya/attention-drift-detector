#!/usr/bin/env bash
# One command demo. No camera, no account, no private data.
# Plays a 45 second clip of a computer drawn person through the real detector.
set -euo pipefail
cd "$(dirname "$0")/.."

# First run, or a setup that broke off half way: look for a Python that fits, then install.
if ! .venv/bin/python -c "import cv2, attention_drift_detector" 2>/dev/null; then
  fitting=""
  for candidate in python3.12 python3.11 python3; do
    if "$candidate" -c "import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 12))" 2>/dev/null; then
      fitting="$candidate"
      break
    fi
  done
  if [ -z "$fitting" ]; then
    echo "This needs Python 3.11 or 3.12, and neither was found. Install one (python.org, or: brew install python@3.12), then run this again. Nothing was changed." >&2
    exit 1
  fi
  "$fitting" scripts/bootstrap.py
fi

# Keeps the demo out of your own sessions. Set ATTENTION_DEMO_DIR to put it somewhere else.
export ATTENTION_DATA_DIR="${ATTENTION_DEMO_DIR:-$PWD/demo_output}"
mkdir -p "$ATTENTION_DATA_DIR"
log="$ATTENTION_DATA_DIR/log.txt"

echo "Playing a 45 second clip of a drawn person. The first 5 seconds teach the tool the resting pose."
echo "One reminder should come: while the person looks down at a phone, and not for the short glance."
echo
.venv/bin/python -m samples.narrate realtime \
  --video samples/drawn_person.mp4 --user-id demo --calibration-seconds 5 \
  --quiet --no-preview --no-open 2>"$log" || { cat "$log"; exit 1; }
.venv/bin/python -m samples.compare_with_script
echo
echo "Open the report saved above in any browser. It loads nothing from the internet."
echo "Now with your own camera (stop with q in the picture window, or Ctrl+C here):"
echo "  .venv/bin/python -m attention_drift_detector.cli.main realtime"
