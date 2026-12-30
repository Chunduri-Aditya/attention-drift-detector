from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HeadPoseThresholds:
    yaw_deg: float = 25.0
    pitch_up_deg: float = 20.0
    pitch_down_deg: float = -30.0


@dataclass(frozen=True, slots=True)
class GazeThresholds:
    """
    How far the iris may sit from the middle of its eye, as a share of the eye's width.
    Set on a drawn face only (docs/showcase/evidence/09-gaze.txt): straight ahead stays
    within 0.03 of the resting value, the corners of the eye read 0.14 to 0.17.
    """

    x: float = 0.11
    # Up and down moved the measured value by only 0.01, too little to use. This limit is
    # out of reach on the drawn face, so eyes that only move up or down do not count.
    y: float = 0.26


@dataclass(frozen=True, slots=True)
class DriftDetectionConfig:
    temporal_window_s: float = 1.0
    drift_seconds_threshold: float = 5.0
    lost_looking_down_s: float = 60.0  # face lost while looking far down: this long "drifting", then "absent"
    nudge_cooldown_s: float = 180.0
    max_consecutive_nudges: int = 3
    recovery_seconds: float = 60.0  # unbroken focus after which the "take a break" count starts again


@dataclass(frozen=True, slots=True)
class BlinkConfig:
    ear_threshold: float = 0.25


@dataclass(frozen=True, slots=True)
class PrivacyConfig:
    persist_raw_frames: bool = False
    local_storage_only: bool = True


@dataclass(frozen=True, slots=True)
class AppConfig:
    target_fps: int = 30
    camera_index: int = 0
    face_visibility_threshold: float = 0.7
    show_preview: bool = True
    head_pose: HeadPoseThresholds = HeadPoseThresholds()
    gaze: GazeThresholds = GazeThresholds()
    drift: DriftDetectionConfig = DriftDetectionConfig()
    blink: BlinkConfig = BlinkConfig()
    privacy: PrivacyConfig = PrivacyConfig()


settings = AppConfig()

