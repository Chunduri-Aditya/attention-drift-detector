"""
Draw the demo clip again with fewer pictures per second, as a slow camera would give.

    .venv/bin/python docs/showcase/evidence/slow_clip.py 15 slow.mp4     (from the project folder)
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from samples.make_sample_clip import SCRIPT, H, W, draw, pose_at

fps, out = int(sys.argv[1]), sys.argv[2]
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
for n in range(int(sum(step[0] for step in SCRIPT) * fps)):
    _, pitch, yaw = pose_at(n / fps)
    writer.write(draw(pitch, yaw))
writer.release()
print(f"drew {n + 1} pictures, {fps} per second")
