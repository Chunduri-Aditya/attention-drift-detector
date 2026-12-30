"""
Save the pictures used on the demo page.

    python docs/showcase/make_images.py     (from the project folder)

The tool itself never writes a picture to disk. This script runs the real
pipeline on the drawn sample clip and keeps six of the frames it would have
shown in its preview window.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["ATTENTION_DATA_DIR"] = tempfile.mkdtemp()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2

from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.pipelines.realtime_pipeline import run_realtime_pipeline

KEEP = {3: "1-learning", 9: "2-focused", 13.5: "3-glance", 26: "4-phone", 37: "5-away", 43: "6-back"}
wanted = {int(second * 30): name for second, name in KEEP.items()}
shown = 0


def save_instead_of_show(_title: str, frame) -> None:
    global shown
    if shown in wanted:
        cv2.imwrite(str(Path(__file__).with_name(f"{wanted[shown]}.jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    shown += 1


cv2.imshow = save_instead_of_show
cv2.waitKey = lambda _ms: 0
cv2.destroyAllWindows = lambda: None
run_realtime_pipeline(
    video_path=str(ROOT / "samples" / "drawn_person.mp4"), calibration_seconds=5, show_preview=True, generate_report=False
)
