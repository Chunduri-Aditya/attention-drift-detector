"""Eyes alone can count as drift. Checked on the drawn face, with the head held still."""
from datetime import datetime

import pytest

from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import FrameFeatures
from attention_drift_detector.config.settings import settings
from attention_drift_detector.state_estimation.attention_classifier import AttentionClassifier
from attention_drift_detector.state_estimation.calibrator import Calibrator
from attention_drift_detector.tracking.face_mesh_extractor import FaceMeshExtractor
from attention_drift_detector.tracking.gaze_estimator import GazeEstimator
from attention_drift_detector.tracking.head_pose_estimator import HeadPoseEstimator
from samples.make_sample_clip import draw

FOCUSED, DRIFTING = AttentionState.FOCUSED, AttentionState.DRIFTING


def _look(pupil: tuple[float, float]) -> FrameFeatures:
    face = FaceMeshExtractor().extract(draw(0.0, 0.0, pupil))
    points, size = face.landmarks_px, face.image_size
    return FrameFeatures(
        datetime(2026, 1, 1), HeadPoseEstimator().estimate(points, size), GazeEstimator().estimate(points, size), False, 1.0
    )


def _calibrated() -> AttentionClassifier:
    calibrator = Calibrator(window_seconds=1.0, fps=30)
    for _ in range(30):
        calibrator.update(_look((0.0, 0.0)))
    classifier = AttentionClassifier(settings)
    classifier.apply_calibration(calibrator.result)
    return classifier


@pytest.mark.parametrize("make_classifier", [lambda: AttentionClassifier(settings), _calibrated], ids=["fixed", "calibrated"])
@pytest.mark.parametrize(
    ("pupil", "expected"),
    [((0.0, 0.0), FOCUSED), ((-0.3, 0.0), FOCUSED), ((0.3, 0.0), FOCUSED), ((-1.0, 0.0), DRIFTING), ((1.0, 0.0), DRIFTING)],
)
def test_eyes_in_the_corner_are_drifting_with_a_still_head(make_classifier, pupil, expected):
    assert make_classifier().predict(_look(pupil)).state == expected


def test_a_resting_gaze_off_centre_does_not_widen_the_limit():
    calibrator = Calibrator(window_seconds=1.0, fps=30)
    for _ in range(30):
        calibrator.update(FrameFeatures(datetime(2026, 1, 1), (0.0, 0.0, 0.0), (0.2, 0.2, 0.96), False, 1.0))

    # The resting gaze is subtracted before the limit is applied, so it must not be added to it too.
    assert calibrator.result.gaze_x_threshold == settings.gaze.x
    assert calibrator.result.gaze_y_threshold == settings.gaze.y
