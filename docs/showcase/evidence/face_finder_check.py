"""
Compare this project's face finder (OpenCV runs the model) with Google's own
mediapipe package, on 88 drawn poses and one public domain portrait.

Needs `mediapipe` 1.1.0, which the project itself does not use. That package
contains a usage reporter to Google, so do not install it just for this.

    python docs/showcase/evidence/face_finder_check.py     (from the project folder)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from attention_drift_detector.tracking.face_mesh_extractor import _MODEL_PATH, FaceMeshExtractor
from attention_drift_detector.tracking.head_pose_estimator import HeadPoseEstimator
from samples.make_sample_clip import draw

google = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_MODEL_PATH), delegate=BaseOptions.Delegate.CPU),
        num_faces=1, min_face_detection_confidence=0.7, min_face_presence_confidence=0.7,
    )
)
pictures = [cv2.imread(str(Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"))]
pictures += [draw(pitch, yaw) for pitch in range(-40, 31, 10) for yaw in range(-50, 51, 10)]
distances, angles, found = [], [], 0
for picture in pictures:
    h, w = picture.shape[:2]
    theirs = google.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(picture[:, :, ::-1])))
    ours = FaceMeshExtractor().extract(picture).landmarks_px
    if ours is None or not theirs.face_landmarks:
        continue
    found += 1
    points = np.array([(p.x * w, p.y * h) for p in theirs.face_landmarks[0]], np.float32)
    distances.append(np.linalg.norm(ours - points, axis=1).mean() / np.ptp(points[:, 0]) * 100)
    pose = HeadPoseEstimator()
    angles.append(np.abs(np.subtract(pose.estimate(ours, (w, h)), pose.estimate(points, (w, h))))[:2])
tilt, turn = np.mean(angles, axis=0)
print(f"face found by both: {found} of {len(pictures)} pictures")
print(f"average distance between the points: {np.mean(distances):.1f} % of the face width")
print(f"average difference in head angle: tilt {tilt:.1f}, turn {turn:.1f} degrees")
