"""
How far do the eyes have to move before the program can tell? Measured on the
drawn face, because its pupils can be put exactly where we want them.

    .venv/bin/python docs/showcase/evidence/gaze_check.py     (from the project folder)

A gaze value is the distance of the iris from the middle of its eye, as a share
of the eye's width. Nobody real was measured.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attention_drift_detector.config.settings import settings
from attention_drift_detector.tracking.face_mesh_extractor import FaceMeshExtractor
from attention_drift_detector.tracking.gaze_estimator import GazeEstimator
from samples.make_sample_clip import FPS, LEFT_EYE, RIGHT_EYE, VERTICES, _project, draw, pose_at, rotation


def gaze(picture, finder=None):
    face = (finder or FaceMeshExtractor()).extract(picture)
    if face.landmarks_px is None:
        return None
    return np.array(GazeEstimator().estimate(face.landmarks_px, face.image_size)[:2])


def show(value) -> str:
    return "no face" if value is None else f"{value[0]:+.3f} {value[1]:+.3f}"


print("1. Head still, only the pupils move. Values: sideways, down.\n")
print(f"{'pupils':<28}{'640 wide':<18}{'1280 wide':<18}")
for name, pupil in [
    ("middle", (0, 0)),
    ("a third to the left", (-0.33, 0)), ("a third to the right", (0.33, 0)),
    ("half way left", (-0.5, 0)), ("half way right", (0.5, 0)),
    ("left corner", (-1, 0)), ("right corner", (1, 0)),
    ("half way up", (0, -0.5)), ("half way down", (0, 0.5)),
    ("upper lid", (0, -1)), ("lower lid", (0, 1)),
    ("lower left corner", (-1, 1)), ("lower right corner", (1, 1)),
]:
    small = draw(0, 0, pupil)
    large = cv2.resize(small, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    print(f"{name:<28}{show(gaze(small)):<18}{show(gaze(large)):<18}")

print("\n2. Pupils in the middle, only the head moves. Tilt and turn in degrees.\n")
for pitch, yaw in [(0, -10), (0, 10), (10, 0), (-10, 0), (-10, 10), (0, -20), (0, 20), (-20, 0), (-30, 0)]:
    print(f"tilt {pitch:+4d}, turn {yaw:+4d}         {show(gaze(draw(pitch, yaw)))}")

closed = draw(0, 0)
points = np.round(_project(VERTICES, rotation(0, 0))[0]).astype(np.int32)
for eye in (LEFT_EYE, RIGHT_EYE):
    cv2.fillPoly(closed, [cv2.convexHull(points[eye])], (140, 175, 228))  # skin over the eye, a dark line for the lashes
    cv2.line(closed, points[eye[0]].tolist(), points[eye[8]].tolist(), (45, 55, 80), 2, cv2.LINE_AA)
print(f"eyes closed                  {show(gaze(cv2.GaussianBlur(closed, (0, 0), 0.8)))}")

print("\n3. Noise: every picture of the sample clip in which the drawn person looks straight ahead.\n")
finder, values = FaceMeshExtractor(), []
capture = cv2.VideoCapture(str(ROOT / "samples" / "drawn_person.mp4"))
number = 0
while True:
    ok, picture = capture.read()
    if not ok:
        break
    second = number / FPS
    value = gaze(picture, finder)
    # one second after a change of action, the head has settled
    if value is not None and pose_at(second)[0] == "looks at the screen" and pose_at(max(0.0, second - 1))[0] == "looks at the screen":
        values.append(value)
    number += 1
values = np.array(values)
middle = values.mean(axis=0)
print(f"{len(values)} pictures, average {show(middle)}, spread (standard deviation) {show(values.std(axis=0))}")
print(f"furthest from the average: {show(np.abs(values - middle).max(axis=0))}")
print(f"\nLimits in use, from the resting value: sideways {settings.gaze.x}, down or up {settings.gaze.y}.")
print("Sideways the limit sits between 'a third' and 'half way'. Up and down hardly change the value, so they do not count.")
