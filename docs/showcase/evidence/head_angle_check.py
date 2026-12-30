"""
Head angles before and after the fix, on faces drawn at known angles and on one
real portrait (a public domain photo that ships with matplotlib).

    python docs/showcase/evidence/head_angle_check.py     (from the project folder)
"""
import subprocess
import sys
import types
from pathlib import Path

import cv2
import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attention_drift_detector.tracking.face_mesh_extractor import FaceMeshExtractor
from attention_drift_detector.tracking.head_pose_estimator import HeadPoseEstimator
from samples.make_sample_clip import draw

old = types.ModuleType("old")
source = subprocess.run(
    ["git", "show", "c5f4757:attention_drift_detector/tracking/head_pose_estimator.py"],
    cwd=ROOT, capture_output=True, text=True, check=True,
).stdout
exec(source, old.__dict__)


def angles(picture) -> tuple:
    finder = FaceMeshExtractor()
    face = finder.extract(picture)
    finder.close()
    if face.landmarks_px is None:
        return None, None
    args = (face.landmarks_px, face.image_size)
    return old.HeadPoseEstimator().estimate(*args), HeadPoseEstimator().estimate(*args)


print("Angles in degrees. Tilt: + is up, - is down. Turn: size only.")
print(f"{'picture':<30}{'drawn tilt/turn':<18}{'before the fix':<18}after the fix")
for name, pitch, yaw in [
    ("looks at the camera", 0, 0), ("looks up", 20, 0), ("looks down", -38, 0),
    ("turned a little", 0, 15), ("turned a lot", 0, 38),
]:
    before, after = angles(draw(pitch, yaw))
    print(f"{name:<30}{f'{pitch} / {yaw}':<18}{f'{before[0]:.0f} / {abs(before[1]):.0f}':<18}{after[0]:.0f} / {abs(after[1]):.0f}")
photo = cv2.imread(str(Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"))
before, after = angles(photo)
print(f"{'real portrait photo':<30}{'not known':<18}{f'{before[0]:.0f} / {abs(before[1]):.0f}':<18}{after[0]:.0f} / {abs(after[1]):.0f}")

errors, missed = [], 0
for pitch in range(-40, 31, 10):
    for yaw in range(-50, 51, 10):
        _, after = angles(draw(pitch, yaw))
        if after is None:
            missed += 1
            continue
        errors.append((abs(after[0] - pitch), abs(abs(after[1]) - abs(yaw))))
tilt, turn = np.mean(errors, axis=0)
print(f"\nAfter the fix, over {len(errors)} drawn poses ({missed} not found): average error tilt {tilt:.1f}, turn {turn:.1f}")
