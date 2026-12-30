"""
Thin wrapper around the trained sklearn pipeline saved by trainer.py.

The AttentionClassifier checks for a trained model at startup and
automatically uses it when available, falling back to rule-based logic
if the model file is missing or fails to load.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..common.types import AttentionEvent, FrameFeatures

from ..common.types import FEATURE_VERSION
from ..config.paths import MODELS_DIR

_DEFAULT_MODEL_PATH = MODELS_DIR / "attention_model.joblib"

FEATURE_ORDER = [
    "yaw", "pitch", "roll",
    "gaze_x", "gaze_y", "gaze_z",
    "blink", "face_visibility",
]
LABEL_NAMES = ["focused", "drifting", "absent"]


class MLAttentionClassifier:
    """
    Wraps a joblib-serialized sklearn Pipeline (scaler + classifier).

    Usage:
        clf = MLAttentionClassifier.load()  # returns None if no model
        if clf:
            event = clf.predict(features)
    """

    def __init__(self, pipeline: object, model_path: Path) -> None:
        self._pipeline = pipeline
        self.model_path = model_path

    # ── factory ───────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, model_path: Path = _DEFAULT_MODEL_PATH) -> "MLAttentionClassifier | None":
        """Return a loaded classifier, or None (and print why) if there is none that fits."""
        if not model_path.exists():
            print(f"[classifier] no trained model at {model_path}; using rule-based.")
            return None
        facts = model_path.with_suffix(".json")  # written next to the model by trainer.py
        try:
            version = json.loads(facts.read_text(encoding="utf-8")).get("feature_version") if facts.exists() else None
        except (OSError, ValueError, AttributeError) as exc:  # damaged, or not the facts trainer.py writes
            print(f"[classifier] {facts.name} next to the model is damaged ({exc}); using rule-based.")
            return None
        if version != FEATURE_VERSION:
            print(
                f"[classifier] {model_path.name} was trained with an older way of measuring head and eyes, "
                "so it does not fit; using rule-based. Collect new data and train again."
            )
            return None
        try:
            import joblib
            pipeline = joblib.load(model_path)
            return cls(pipeline, model_path)
        except Exception as exc:  # noqa: BLE001
            import warnings
            warnings.warn(
                f"Failed to load ML model from {model_path}: {exc}. "
                "Falling back to rule-based classifier.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

    @classmethod
    def is_available(cls, model_path: Path = _DEFAULT_MODEL_PATH) -> bool:
        return model_path.exists()

    # ── inference ─────────────────────────────────────────────────────────────

    def predict(self, features: "FrameFeatures") -> "AttentionEvent":
        """Return an AttentionEvent using the trained ML model."""
        import numpy as np

        from ..common.enums import AttentionState
        from ..common.types import AttentionEvent

        pitch, yaw, roll = features.head_angles_deg
        gaze_x, gaze_y, gaze_z = features.gaze_vector

        # Order must match FEATURE_ORDER / the trained model's feature_cols.
        vec = np.array([[
            yaw,
            pitch,
            roll,
            gaze_x,
            gaze_y,
            gaze_z,
            float(features.blink),
            features.face_visibility,
        ]], dtype=np.float32)

        # One column per label seen in training, which can be fewer than three
        proba = self._pipeline.predict_proba(vec)[0]
        column = int(proba.argmax())
        label_idx = int(self._pipeline.classes_[column])
        confidence = float(proba[column])

        state_map = {
            0: AttentionState.FOCUSED,
            1: AttentionState.DRIFTING,
            2: AttentionState.ABSENT,
        }

        return AttentionEvent(
            timestamp=features.timestamp,
            state=state_map.get(label_idx, AttentionState.DRIFTING),
            confidence=confidence,
            source="ml",
        )
