"""Head angles, checked against known rotations of MediaPipe's canonical face."""
import numpy as np
import pytest

from attention_drift_detector.tracking.head_pose_estimator import HeadPoseEstimator
from samples.make_sample_clip import H, VERTICES, W, _project, rotation


def _estimate(pitch: float, yaw: float) -> tuple[float, float, float]:
    points, _ = _project(VERTICES, rotation(pitch, yaw))
    return HeadPoseEstimator().estimate(points, (W, H))


def test_face_looking_at_camera_has_no_rotation():
    # Used to come out as a pitch of about 177 degrees, so every frame was "drifting".
    assert np.allclose(_estimate(0, 0), 0.0, atol=1.0)


@pytest.mark.parametrize("pitch", [-40, -20, 20])
def test_pitch_is_positive_when_looking_up(pitch):
    estimated, yaw, _ = _estimate(pitch, 0)
    assert estimated == pytest.approx(pitch, abs=1.0)
    assert yaw == pytest.approx(0, abs=1.0)


@pytest.mark.parametrize("yaw", [-40, -15, 15, 40])
def test_size_of_a_sideways_turn(yaw):
    pitch, estimated, _ = _estimate(0, yaw)
    assert abs(estimated) == pytest.approx(abs(yaw), abs=1.0)
    assert pitch == pytest.approx(0, abs=1.0)
