"""
Thread-safe hand state container for multi-threaded hand tracking.

This module provides a thread-safe data structure that allows the tracking
thread to update hand landmarks while the main renderer thread reads the
latest state without blocking.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import List, Optional

from src.hand_tracking.detector import DetectedHand


@dataclass
class HandState:
    """Thread-safe container for hand tracking data.
    
    Attributes
    ----------
    left_hand : Optional[DetectedHand]
        Latest detected left hand, or None if not detected.
    right_hand : Optional[DetectedHand]
        Latest detected right hand, or None if not detected.
    all_hands : List[DetectedHand]
        All detected hands (up to 2).
    """
    
    left_hand: Optional[DetectedHand] = None
    right_hand: Optional[DetectedHand] = None
    all_hands: List[DetectedHand] = field(default_factory=list)
    
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    
    def update(self, hands: List[DetectedHand]) -> None:
        """Update the hand state with new detection results (thread-safe).
        
        Parameters
        ----------
        hands : List[DetectedHand]
            Latest hand detection results from MediaPipe.
        """
        with self._lock:
            self.all_hands = hands
            self.left_hand = None
            self.right_hand = None
            
            for hand in hands:
                if hand.label == "Left" and self.left_hand is None:
                    self.left_hand = hand
                elif hand.label == "Right" and self.right_hand is None:
                    self.right_hand = hand
    
    def get_left_hand(self) -> Optional[DetectedHand]:
        """Get the latest left hand (thread-safe)."""
        with self._lock:
            return self.left_hand
    
    def get_right_hand(self) -> Optional[DetectedHand]:
        """Get the latest right hand (thread-safe)."""
        with self._lock:
            return self.right_hand
    
    def get_all_hands(self) -> List[DetectedHand]:
        """Get all detected hands (thread-safe)."""
        with self._lock:
            return self.all_hands.copy()
    
    def clear(self) -> None:
        """Clear all hand data (thread-safe)."""
        with self._lock:
            self.left_hand = None
            self.right_hand = None
            self.all_hands = []

