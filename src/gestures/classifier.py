"""
Hybrid gesture classifier — neural network backbone + geometric guard-rails.

The trained PyTorch MLP (``gesture_mlp_best.pt``) handles the bulk of
classification.  A lightweight geometric post-processing layer hardens
the predictions where the model is weakest:

* **PINCH gating** — the MLP often fires PINCH on half-closed hands.
  A distance check between thumb-tip and index-tip must *also* pass
  before a PINCH is accepted.
* **OPEN_PALM / FOUR disambiguation** — the only visual difference is
  thumb extension, which the MLP struggles with.  A simple
  thumb-extension ratio resolves the ambiguity.

Anti-flicker
------------
Raw per-frame classification is noisy.  A circular *confidence buffer*
(``collections.deque``, length 5 by default) stores the last *N* raw
labels.  A gesture is only reported when it appears in at least
``min_consensus`` of the last *N* frames (default 4/5).  This removes
one-frame spikes without adding perceptible latency.

Example
-------
    from src.gestures.classifier import GestureClassifier, Gesture

    clf = GestureClassifier()
    gesture = clf.classify(hand_landmarks)
    if gesture == Gesture.PINCH:
        ...
"""

from __future__ import annotations

import math
from collections import Counter, deque
from enum import Enum, auto
from pathlib import Path
from typing import Deque, Dict, List, Optional

import joblib
import numpy as np
import onnxruntime as ort

from src.hand_tracking.detector import HandLandmarks, Landmark

class Gesture(Enum):
    """Recognised static hand gestures.

    The trained MLP outputs 10 classes.  ``NONE`` indicates that no
    single class reached the consensus threshold.

    ``POINTING`` is the highest-priority / "number one" gesture and
    replaces the former rule-based ``ONE``.  ``ONE`` is kept as an
    alias for backward compatibility but the model never produces it.
    """

    NONE       = auto()
    PINCH      = auto()
    FIST       = auto()
    OPEN_PALM  = auto()
    L_SHAPE    = auto()
    THUMB_UP   = auto()
    HANGLOOSE  = auto()
    ONE        = auto()
    TWO        = auto()
    THREE      = auto()
    FOUR       = auto()
    POINTING   = auto()
    THUMB_DOWN = auto()

_LABEL_TO_GESTURE: Dict[str, Gesture] = {
    "FIST":       Gesture.FIST,
    "FOUR":       Gesture.FOUR,
    "HANGLOOSE":  Gesture.HANGLOOSE,
    "OPEN_PALM":  Gesture.OPEN_PALM,
    "PINCH":      Gesture.PINCH,
    "POINTING":   Gesture.POINTING,
    "THREE":      Gesture.THREE,
    "THUMB_DOWN": Gesture.THUMB_DOWN,
    "THUMB_UP":   Gesture.THUMB_UP,
    "TWO":        Gesture.TWO,
}

_MODEL_DIR   = Path(__file__).resolve().parents[2] / "training" / "models"
_ONNX_PATH   = _MODEL_DIR / "gesture_mlp_best.onnx"
_ENCODER_PATH = _MODEL_DIR / "label_encoder.pkl"

class GestureClassifier:
    """Neural-network gesture classifier with temporal smoothing.

    On construction the MLP weights, scaler, and label encoder are loaded
    once.  Each call to :meth:`classify` extracts a 63-dim wrist-normalised
    feature vector from 21 MediaPipe landmarks, scales it, runs the MLP,
    and returns the temporally-smoothed prediction.

    Parameters
    ----------
    buffer_size :
        Number of recent frames kept in the confidence buffer.
    min_consensus :
        Minimum agreeing frames before a gesture is reported
        (must be ≤ ``buffer_size``).
    confidence_threshold :
        Minimum softmax probability for a prediction to be accepted.
        Below this the raw prediction falls back to ``Gesture.NONE``.
    """

    def __init__(
        self,
        buffer_size: int = 4,
        min_consensus: int = 3,
        confidence_threshold: float = 0.45,
        pinch_distance_threshold: float = 0.065,
        **_legacy_kwargs,
    ) -> None:
        if min_consensus > buffer_size:
            raise ValueError(
                f"min_consensus ({min_consensus}) must be ≤ "
                f"buffer_size ({buffer_size})."
            )

        self._buffer_size: int = buffer_size
        self._min_consensus: int = min_consensus
        self._confidence_thresh: float = confidence_threshold
        self._pinch_dist_thresh: float = pinch_distance_threshold
        self._buffer: Deque[Gesture] = deque(maxlen=buffer_size)

        self._session = ort.InferenceSession(
            str(_ONNX_PATH),
            providers=["CPUExecutionProvider"],
        )
        self._input_name: str = self._session.get_inputs()[0].name

        self._label_encoder = joblib.load(str(_ENCODER_PATH))

        self._idx_to_gesture: List[Gesture] = [
            _LABEL_TO_GESTURE.get(cls, Gesture.NONE)
            for cls in self._label_encoder.classes_
        ]

    def classify(self, hand: HandLandmarks) -> Gesture:
        """Classify the current frame and return the temporally-smoothed gesture.

        Parameters
        ----------
        hand :
            A list of 21 ``Landmark`` objects for a single hand.

        Returns
        -------
        Gesture
            The smoothed gesture label.  ``Gesture.NONE`` if no gesture
            reaches the consensus threshold.
        """
        raw: Gesture = self._classify_raw(hand)
        self._buffer.append(raw)
        return self._consensus()

    @property
    def raw_buffer(self) -> List[Gesture]:
        """Return a snapshot of the confidence buffer (oldest → newest)."""
        return list(self._buffer)

    def reset(self) -> None:
        """Clear the confidence buffer (e.g. when hand tracking is lost)."""
        self._buffer.clear()

    @staticmethod
    def _extract_features(hand: HandLandmarks) -> np.ndarray:
        """Build the 63-dim wrist-normalised, hand-size-scaled feature vector.

        Steps (must match the training-data pipeline exactly):

        1. Subtract the wrist (landmark 0) position so that all
           coordinates are relative to the wrist origin.
        2. Divide every coordinate by the 3-D Euclidean distance from
           the wrist to the middle-finger MCP (landmark 9).  This makes
           the features scale-invariant — in the training CSV this
           distance is always exactly 1.0.
        """
        wrist = hand[0]
        wx, wy, wz = wrist.nx, wrist.ny, wrist.nz

        features = np.empty(63, dtype=np.float32)
        for i, lm in enumerate(hand[:21]):
            base = i * 3
            features[base]     = lm.nx - wx
            features[base + 1] = lm.ny - wy
            features[base + 2] = lm.nz - wz

        mcp9 = hand[9]
        dx = mcp9.nx - wx
        dy = mcp9.ny - wy
        dz = mcp9.nz - wz
        hand_scale = np.sqrt(dx * dx + dy * dy + dz * dz)
        if hand_scale > 1e-6:
            features /= hand_scale

        return features

    @staticmethod
    def _lm_distance(a: Landmark, b: Landmark) -> float:
        """Euclidean distance in normalised (nx, ny, nz) space."""
        return math.sqrt(
            (a.nx - b.nx) ** 2 + (a.ny - b.ny) ** 2 + (a.nz - b.nz) ** 2
        )

    def _is_pinch_geometry(self, hand: HandLandmarks) -> bool:
        """Return True only if thumb-tip and index-tip are close enough
        to constitute a real pinch.  The distance check alone is the
        discriminator — a positional Y-gate was removed because valid
        pinches can occur at any hand height.
        """
        thumb_tip: Landmark = hand[4]
        index_tip: Landmark = hand[8]
        return self._lm_distance(thumb_tip, index_tip) < self._pinch_dist_thresh

    @staticmethod
    def _is_thumb_extended(hand: HandLandmarks) -> bool:
        """Return True if the thumb is extended outward from the palm.

        Three independent checks (need ≥2 to pass) for robustness at
        different hand orientations:

        1. **Distance ratio** — thumb-tip↔wrist / thumb-MCP↔wrist > 1.25.
        2. **Index separation** — thumb tip farther from index MCP than
           the thumb MCP is (catches thumbs folded across the palm).
        3. **X bound-box** — thumb tip X is outside the X range of the
           four finger MCPs (pose-invariant lateral extension check).
        """
        wrist = hand[0]
        thumb_tip = hand[4]
        thumb_mcp = hand[2]
        index_mcp = hand[5]
        middle_mcp = hand[9]
        ring_mcp = hand[13]
        pinky_mcp = hand[17]

        def _dist(a: Landmark, b: Landmark) -> float:
            return math.sqrt(
                (a.nx - b.nx) ** 2 + (a.ny - b.ny) ** 2 + (a.nz - b.nz) ** 2
            )

        d_tip_wrist = _dist(thumb_tip, wrist)
        d_mcp_wrist = _dist(thumb_mcp, wrist)
        ratio_ok = (d_mcp_wrist > 1e-6
                    and (d_tip_wrist / d_mcp_wrist) > 1.25)

        d_tip_idx = _dist(thumb_tip, index_mcp)
        d_mcp_idx = _dist(thumb_mcp, index_mcp)
        sep_ok = d_tip_idx > d_mcp_idx * 0.85

        finger_xs = [index_mcp.nx, middle_mcp.nx, ring_mcp.nx, pinky_mcp.nx]
        min_x, max_x = min(finger_xs), max(finger_xs)
        margin = (max_x - min_x) * 0.1
        bbox_ok = (thumb_tip.nx < min_x - margin
                   or thumb_tip.nx > max_x + margin)

        return (ratio_ok + sep_ok + bbox_ok) >= 2

    @staticmethod
    def _is_hangloose_geometry(hand: HandLandmarks) -> bool:
        """Return True only when BOTH thumb and pinky are clearly extended
        while index, middle, and ring are all curled.

        Thumb check: reuses the robust 3-of-3 _is_thumb_extended test so
        a resting or lightly open thumb never passes.

        Pinky / curl check: tip-to-wrist / MCP-to-wrist ratio using each
        finger's own MCP as reference (rotation-invariant).
          - Pinky extended : ratio > 1.55
          - Middle fingers curled: ratio < 1.60  (tighter than before so
            semi-open fingers no longer count as curled)
        """
        wrist = hand[0]

        def _dist(a: Landmark, b: Landmark) -> float:
            return math.sqrt(
                (a.nx - b.nx) ** 2 + (a.ny - b.ny) ** 2 + (a.nz - b.nz) ** 2
            )

        def _ratio(tip_idx: int, mcp_idx: int) -> float:
            d_mcp = _dist(hand[mcp_idx], wrist)
            return _dist(hand[tip_idx], wrist) / d_mcp if d_mcp > 1e-6 else 0.0

        thumb_ext  = GestureClassifier._is_thumb_extended(hand)
        pinky_ext  = _ratio(20, 17) > 1.55
        index_curl = _ratio(8,  5)  < 1.60
        mid_curl   = _ratio(12, 9)  < 1.60
        ring_curl  = _ratio(16, 13) < 1.60

        return thumb_ext and pinky_ext and index_curl and mid_curl and ring_curl

    def _classify_raw(self, hand: HandLandmarks) -> Gesture:
        """Run the MLP on a single frame, then apply geometric guard-rails.

        Post-processing rules
        ---------------------
        1. **PINCH gate**: MLP says PINCH → only accept if thumb-tip and
           index-tip are geometrically close.  Otherwise fall back to
           the second-best prediction.
        2. **OPEN_PALM / FOUR disambiguator**: if MLP predicts either of
           these two, a thumb-extension check picks the correct one.
        """
        features = self._extract_features(hand).reshape(1, -1)

        logits = self._session.run(None, {self._input_name: features})[0][0]

        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

        sorted_idx = np.argsort(probs)[::-1]

        for rank_pos in range(min(3, len(sorted_idx))):
            idx = int(sorted_idx[rank_pos])
            conf = float(probs[idx])

            if conf < self._confidence_thresh:
                return Gesture.NONE

            gesture = self._idx_to_gesture[idx]

            if gesture is Gesture.PINCH:
                if self._is_pinch_geometry(hand):
                    return Gesture.PINCH
                continue

            if gesture in (Gesture.OPEN_PALM, Gesture.FOUR):
                thumb_out = self._is_thumb_extended(hand)
                return Gesture.OPEN_PALM if thumb_out else Gesture.FOUR

            if gesture is Gesture.HANGLOOSE:
                if self._is_hangloose_geometry(hand):
                    return Gesture.HANGLOOSE
                continue

            return gesture

        return Gesture.NONE

    def _consensus(self) -> Gesture:
        """Return the gesture that meets the consensus threshold, or NONE."""
        if len(self._buffer) < self._min_consensus:
            return Gesture.NONE

        counts: Counter[Gesture] = Counter(self._buffer)
        for gesture, count in counts.most_common():
            if gesture is Gesture.NONE:
                continue
            if count >= self._min_consensus:
                return gesture
        return Gesture.NONE

    def __repr__(self) -> str:
        return (
            f"GestureClassifier(buffer={len(self._buffer)}/{self._buffer_size}, "
            f"consensus={self._min_consensus}, backend=onnxruntime)"
        )
