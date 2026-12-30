"""
How far can the drawn head tilt or turn before the program loses the face?

    .venv/bin/python docs/showcase/evidence/angle_sweep.py     (from the project folder)

The head moves one degree per picture, as in a real session, where the search
starts from the last place the face was seen. A drawing, not a real person.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attention_drift_detector.tracking.face_mesh_extractor import FaceMeshExtractor
from attention_drift_detector.tracking.head_pose_estimator import HeadPoseEstimator
from samples.make_sample_clip import draw


def sweep(name: str, pose) -> None:
    finder, measured, lost_at = FaceMeshExtractor(), None, None
    print(f"\n{name}")
    print(f"{'drawn angle':<14}{'measured tilt / turn'}")
    for angle in range(0, 86):
        face = finder.extract(draw(*pose(angle)))
        if face.landmarks_px is None:
            lost_at = lost_at or angle
            text = "no face"
        else:
            measured = HeadPoseEstimator().estimate(face.landmarks_px, face.image_size)
            text = f"{measured[0]:+.0f} / {measured[1]:+.0f}"
        if angle % 10 == 0 or angle == lost_at:
            print(f"{angle:<14}{text}")
    print("never lost" if lost_at is None else f"first lost at {lost_at} degrees")


sweep("Head tilts down", lambda angle: (-angle, 0))
sweep("Head tilts up", lambda angle: (angle, 0))
sweep("Head turns to the right of the picture", lambda angle: (0, angle))
sweep("Head turns to the left of the picture", lambda angle: (0, -angle))
