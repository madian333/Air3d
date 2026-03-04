"""
Static-gesture classifier with temporal confidence buffering.

Detects three gestures from a single hand's landmarks:

* **PINCH** — index-finger tip close to thumb tip.
* **FIST** — all four finger tips folded toward the palm.
* **OPEN_PALM** — all four fingers extended away from the wrist.

Anti-flicker
------------
Raw per-frame classification is noisy.  A circular *confidence buffer*
(``collections.deque``, length 5 by default) stores the last *N* raw
labels.  A gesture is only reported when it appears in at least
``min_consensus`` of the last *N* frames (default 4/5).  This removes
one-frame spikes without adding perceptible latency.

All distance calculations use **normalised** coordinates (``use_pixel=False``)
via ``HandDetector.get_distance`` so the thresholds are resolution-independent.

Example
-------
    from src.gestures.classifier import GestureClassifier, Gesture

    clf = GestureClassifier()
    gesture = clf.classify(hand_landmarks)
    if gesture == Gesture.PINCH:
        ...
"""

from __future__ import annotations

from collections import Counter, deque
from enum import Enum, auto
from typing import Deque, List, Optional

from src.hand_tracking.detector import HandDetector, HandLandmarks, Landmark


                                                                          
              
                                                                          

class Gesture(Enum):
    """Recognised static hand gestures.

    Number gestures (ONE–FOUR) count **consecutive non-thumb fingers**
    starting from the index finger.  They are used as mode-switch signals:

    * 1 finger  → Object tool   (grab / move / rotate)
    * 2 fingers → Vertex tool   (select & drag individual vertices)
    * 3 fingers → Topology tool  (extrude face / split edge)
    * 4 fingers → Build tool     (spawn primitives / duplicate / merge)
    * 5 fingers → Open Palm      (cancel / release)
    """

    NONE = auto()                                              
    PINCH = auto()                                             
    FIST = auto()                            
    OPEN_PALM = auto()                                                
    L_SHAPE = auto()                                            
    THUMB_UP = auto()                                                     
    HANGLOOSE = auto()                                                                 

                                                              
    ONE = auto()                              
    TWO = auto()                                                   
    THREE = auto()                                       
    FOUR = auto()                                                           


                                                                          
                            
                                                                          
                                                                             

_WRIST: int = 0
_THUMB_TIP: int = 4
_THUMB_IP: int = 3
_THUMB_MCP: int = 2
_INDEX_MCP: int = 5
_INDEX_TIP: int = 8
_MIDDLE_MCP: int = 9
_MIDDLE_TIP: int = 12
_RING_MCP: int = 13
_RING_TIP: int = 16
_PINKY_MCP: int = 17
_PINKY_TIP: int = 20

                                                                
_FINGER_TIPS: List[int] = [_INDEX_TIP, _MIDDLE_TIP, _RING_TIP, _PINKY_TIP]
_FINGER_MCPS: List[int] = [_INDEX_MCP, _MIDDLE_MCP, _RING_MCP, _PINKY_MCP]


                                                                          
            
                                                                          

class GestureClassifier:
    """Classifies static hand gestures with temporal smoothing.

    Parameters
    ----------
    pinch_threshold :
        Maximum normalised distance between thumb tip and index tip to
        count as a PINCH.  Lower → stricter.
    fold_threshold :
        A finger is *folded* when {tip↔wrist} < ``fold_threshold`` × {mcp↔wrist}.
        Increase to make FIST detection more lenient.
    extend_threshold :
        A finger is *extended* when {tip↔wrist} > ``extend_threshold`` × {mcp↔wrist}.
        Decrease to make OPEN_PALM more lenient.
    buffer_size :
        Number of recent frames to keep in the confidence buffer.
    min_consensus :
        Minimum number of agreeing frames in the buffer before a gesture
        is reported (must be ≤ ``buffer_size``).
    """

    def __init__(
        self,
        pinch_threshold: float = 0.06,
        fold_threshold: float = 0.85,
        extend_threshold: float = 1.30,
        buffer_size: int = 5,
        min_consensus: int = 4,
    ) -> None:
        if min_consensus > buffer_size:
            raise ValueError(
                f"min_consensus ({min_consensus}) must be ≤ "
                f"buffer_size ({buffer_size})."
            )

        self._pinch_thresh: float = pinch_threshold
        self._fold_thresh: float = fold_threshold
        self._extend_thresh: float = extend_threshold

        self._buffer_size: int = buffer_size
        self._min_consensus: int = min_consensus
        self._buffer: Deque[Gesture] = deque(maxlen=buffer_size)

                                                                          
                
                                                                          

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

                                                                          
                                                  
                                                                          

    def _classify_raw(self, hand: HandLandmarks) -> Gesture:
        """Classify a single frame without temporal smoothing.

        Priority order
        --------------
        1. PINCH  (thumb + index close — action gesture, always wins)
        2. FIST   (all 4 non-thumb fingers folded)
        3. Number gestures (ONE → FOUR) and L_SHAPE / OPEN_PALM
           based on which fingers are extended and thumb state.
        """
                                                          
        thumb_tip: Landmark = hand[_THUMB_TIP]
        index_tip: Landmark = hand[_INDEX_TIP]
        pinch_dist: float = HandDetector.get_distance(
            thumb_tip, index_tip, use_pixel=False,
        )
        if pinch_dist < self._pinch_thresh:
            return Gesture.PINCH

        wrist: Landmark = hand[_WRIST]

                                                                    
        finger_extended: List[bool] = []
        finger_folded: List[bool] = []
        for tip_idx, mcp_idx in zip(_FINGER_TIPS, _FINGER_MCPS):
            tip: Landmark = hand[tip_idx]
            mcp: Landmark = hand[mcp_idx]
            dist_tip_wrist: float = HandDetector.get_distance(
                tip, wrist, use_pixel=False,
            )
            dist_mcp_wrist: float = HandDetector.get_distance(
                mcp, wrist, use_pixel=False,
            )
            if dist_mcp_wrist < 1e-6:
                finger_extended.append(False)
                finger_folded.append(True)
                continue
            ratio: float = dist_tip_wrist / dist_mcp_wrist
            finger_extended.append(ratio > self._extend_thresh)
            finger_folded.append(ratio < self._fold_thresh)

        idx_ext, mid_ext, ring_ext, pinky_ext = finger_extended
        folded_count: int = sum(finger_folded)
        extended_count: int = sum(finger_extended)

                                       
        thumb_mcp: Landmark = hand[_THUMB_MCP]
        d_thumb_tip_wrist: float = HandDetector.get_distance(
            thumb_tip, wrist, use_pixel=False,
        )
        d_thumb_mcp_wrist: float = HandDetector.get_distance(
            thumb_mcp, wrist, use_pixel=False,
        )
        thumb_extended: bool = (
            d_thumb_mcp_wrist > 1e-6
            and d_thumb_tip_wrist / d_thumb_mcp_wrist > self._extend_thresh
        )

                                            
        if folded_count == 4:
                                                 
                                                                                    
                                                                                      
                                                                       
            thumb_dy_mcp = thumb_tip.ny - hand[_THUMB_MCP].ny                          
            thumb_dy_idx = thumb_tip.ny - hand[_INDEX_MCP].ny                        
            if (
                thumb_extended
                and thumb_dy_mcp < -0.10                                              
                and thumb_dy_idx < -0.04                                          
            ):
                return Gesture.THUMB_UP
            return Gesture.FIST

                                                                                         
        idx_folded, mid_folded, ring_folded, pinky_folded = finger_folded
        if (
            thumb_extended
            and pinky_ext
            and idx_folded
            and mid_folded
            and ring_folded
        ):
            return Gesture.HANGLOOSE

                                                                         
        if extended_count == 4 and thumb_extended:
            return Gesture.OPEN_PALM

                                                                    
        if extended_count == 4 and not thumb_extended:
            return Gesture.FOUR

                                                                  
        if idx_ext and mid_ext and ring_ext and not pinky_ext:
            return Gesture.THREE

                                                                
        if idx_ext and mid_ext and not ring_ext:
            return Gesture.TWO

                                                                            
                                                                        
                                                           
        if idx_ext and not mid_ext:
            return Gesture.ONE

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
            f"consensus={self._min_consensus})"
        )