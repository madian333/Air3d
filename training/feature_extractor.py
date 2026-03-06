"""
Feature extraction from MediaPipe hand landmarks.

Pipeline:
    Raw landmarks → Translation (subtract wrist) → Scale normalisation
                  → Flatten to 63-dim vector
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from config import EXPECTED_LANDMARK_COUNT, MIN_DETECTION_CONFIDENCE

def _landmarks_to_array(hand_landmarks) -> np.ndarray:
    """Convert MediaPipe NormalizedLandmarkList to (21, 3) numpy array."""
    pts = []
    for lm in hand_landmarks.landmark:
        pts.append([lm.x, lm.y, lm.z])
    return np.array(pts, dtype=np.float64)

def _translate_to_wrist(landmarks: np.ndarray) -> np.ndarray:
    """Subtract wrist position so all coords are wrist-relative."""
    wrist = landmarks[0].copy()
    return landmarks - wrist

def _scale_normalise(landmarks: np.ndarray) -> Optional[np.ndarray]:
    """
    Divide all coordinates by the Euclidean distance from wrist (index 0)
    to middle-finger MCP (index 9).

    Returns None if the distance is near zero (degenerate hand).
    """
    ref_point = landmarks[9]
    dist = np.linalg.norm(ref_point)
    if dist < 1e-6:
        return None
    return landmarks / dist

def extract_features(hand_landmarks, detection_score: float) -> Optional[List[float]]:
    """
    Full extraction pipeline.

    Parameters
    ----------
    hand_landmarks : mediapipe NormalizedLandmarkList
        The `.landmark` attribute must contain exactly 21 points.
    detection_score : float
        MediaPipe detection confidence for this hand.

    Returns
    -------
    list[float] of length 63, or None if quality checks fail.
    """
    if detection_score < MIN_DETECTION_CONFIDENCE:
        return None

    if len(hand_landmarks.landmark) != EXPECTED_LANDMARK_COUNT:
        return None

    raw = _landmarks_to_array(hand_landmarks)
    translated = _translate_to_wrist(raw)
    normalised = _scale_normalise(translated)

    if normalised is None:
        return None

    feature_vector = normalised.flatten().tolist()
    return feature_vector

def feature_column_names() -> List[str]:
    """Return ordered header names for the 63 feature columns."""
    names = []
    for i in range(EXPECTED_LANDMARK_COUNT):
        for axis in ("x", "y", "z"):
            names.append(f"lm{i}_{axis}")
    return names
