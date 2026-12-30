from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

CLIP = Path(__file__).resolve().parents[1] / "samples" / "drawn_person.mp4"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    os.environ["ATTENTION_DATA_DIR"] = tempfile.mkdtemp(prefix="attention-smoke-")  # not your own sessions
    cli = [sys.executable, "-m", "attention_drift_detector.cli.main"]
    quiet = ["--no-preview", "--no-open"]
    run([*cli, "--help"])
    run([*cli, "realtime", "--dummy", "--max-seconds", "1", *quiet])
    # The real face model on the drawn clip, past the 3 seconds of learning
    run([*cli, "realtime", "--video", str(CLIP), "--calibration-seconds", "3", "--max-seconds", "6", *quiet])
    print("Smoke test passed.")


if __name__ == "__main__":
    main()

