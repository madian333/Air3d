"""
Static hand gesture detection.
"""
from typing import Any

                                     
_INDEX_TIP = 8
_INDEX_MCP = 5
_MIDDLE_TIP = 12
_MIDDLE_MCP = 9
_RING_TIP = 16
_RING_MCP = 13
_PINKY_TIP = 20
_PINKY_MCP = 17

def _is_finger_extended(hand: Any, tip_idx: int, mcp_idx: int) -> bool:
    """Returns True if the finger tip is higher (GL Y) than the MCP."""
                                                               
                                                              
    return hand[tip_idx].gl_y > hand[mcp_idx].gl_y + 0.02

def is_victory_gesture(hand: Any) -> bool:
    """
    Detects the 'Victory' (Peace) sign:
    - Index & Middle extended.
    - Ring & Pinky curled.
    """
    if not hand:
        return False
    
    index_up = _is_finger_extended(hand, _INDEX_TIP, _INDEX_MCP)
    middle_up = _is_finger_extended(hand, _MIDDLE_TIP, _MIDDLE_MCP)
    ring_down = not _is_finger_extended(hand, _RING_TIP, _RING_MCP)
    pinky_down = not _is_finger_extended(hand, _PINKY_TIP, _PINKY_MCP)

    return index_up and middle_up and ring_down and pinky_down

def is_open_palm(hand: Any) -> bool:
    """Detects a flat open palm (Stop gesture)."""
    if not hand:
        return False
    
    return all(_is_finger_extended(hand, tip, mcp) for tip, mcp in [
        (_INDEX_TIP, _INDEX_MCP),
        (_MIDDLE_TIP, _MIDDLE_MCP),
        (_RING_TIP, _RING_MCP),
        (_PINKY_TIP, _PINKY_MCP)
    ])