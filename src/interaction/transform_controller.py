"""
6-DOF transform utilities — translation, rotation and two-hand scaling.

All functions operate on 4×4 *model matrices* (``np.float32``) rather than
mutating mesh vertex data, keeping the geometry immutable and the GPU buffers
untouched.

Palm orientation
----------------
A rotation matrix is derived from three palm landmarks:

* **Wrist**      (id 0)
* **Index MCP**  (id 5)
* **Pinky MCP**  (id 17)

Two edges of the palm triangle give us a tangent and bi-tangent; their cross
product yields the palm normal.  Together they form an orthonormal basis
that serves as the hand's rotation matrix.

Two-hand scale
--------------
When both hands are in PINCH mode the pixel distance between their index-
finger tips is tracked.  The ratio ``current / initial`` gives a uniform
scale factor applied to the model matrix.

Example
-------
    from src.interaction.transform_controller import (
        apply_translation,
        palm_rotation_matrix,
        TwoHandScaler,
    )

    model = apply_translation(model, delta)
    rot   = palm_rotation_matrix(hand)
    model = rot @ model

    scaler = TwoHandScaler()
    scale  = scaler.update(hand_a, hand_b)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from src.gestures.classifier import Gesture, GestureClassifier
from src.hand_tracking.detector import HandDetector, HandLandmarks, Landmark

                                                      
_WRIST: int = 0
_INDEX_MCP: int = 5
_PINKY_MCP: int = 17
_INDEX_TIP: int = 8
_MIDDLE_MCP: int = 9


                                                                          
             
                                                                          

def apply_translation(
    model: np.ndarray,
    delta: np.ndarray | Tuple[float, float, float],
) -> np.ndarray:
    """Return a new model matrix translated by *delta*.

    Parameters
    ----------
    model :
        Current 4×4 float32 model matrix.
    delta :
        ``(dx, dy, dz)`` displacement in world space.

    Returns
    -------
    np.ndarray
        The translated 4×4 model matrix (``float32``).
    """
    d: np.ndarray = np.asarray(delta, dtype=np.float32).ravel()
    t = np.eye(4, dtype=np.float32)
    t[0, 3] = d[0]
    t[1, 3] = d[1]
    t[2, 3] = d[2]
    return (t @ model).astype(np.float32)


                                                                          
                                
                                                                          

def _normalize(v: np.ndarray) -> np.ndarray:
    n: float = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def palm_rotation_matrix(hand: HandLandmarks) -> np.ndarray:
    """Derive a 4×4 rotation matrix from the palm's orientation.

    The matrix is built from an orthonormal basis constructed as follows:

    1. **tangent** = normalise(index_mcp − wrist)    → roughly "fingers" direction
    2. **bi-tangent** = normalise(pinky_mcp − wrist) → across the palm
    3. **normal** = tangent × bi-tangent              → palm facing direction

    The result is re-orthogonalised via Gram-Schmidt and embedded in a 4×4
    matrix suitable for pre-multiplying a model matrix.

    Parameters
    ----------
    hand :
        21-element landmark list for one hand.

    Returns
    -------
    np.ndarray
        A 4×4 float32 rotation matrix.
    """
    wrist: Landmark = hand[_WRIST]
    idx_mcp: Landmark = hand[_INDEX_MCP]
    pnk_mcp: Landmark = hand[_PINKY_MCP]

                                                                           
    w = np.array([wrist.gl_x, wrist.gl_y, wrist.gl_z], dtype=np.float32)
    i = np.array([idx_mcp.gl_x, idx_mcp.gl_y, idx_mcp.gl_z], dtype=np.float32)
    p = np.array([pnk_mcp.gl_x, pnk_mcp.gl_y, pnk_mcp.gl_z], dtype=np.float32)

                       
    tangent: np.ndarray = _normalize(i - w)                      
    bitangent: np.ndarray = _normalize(p - w)                     
    normal: np.ndarray = _normalize(np.cross(tangent, bitangent))

                                                                    
    bitangent = _normalize(np.cross(normal, tangent))
    tangent = _normalize(np.cross(bitangent, normal))

    rot = np.eye(4, dtype=np.float32)
    rot[0, 0:3] = tangent
    rot[1, 0:3] = bitangent
    rot[2, 0:3] = normal
    return rot


def apply_rotation(
    model: np.ndarray,
    hand: HandLandmarks,
) -> np.ndarray:
    """Return a new model matrix rotated to match the palm's orientation.

    Parameters
    ----------
    model :
        Current 4×4 float32 model matrix.
    hand :
        Landmark list for the controlling hand.

    Returns
    -------
    np.ndarray
        The rotated 4×4 model matrix.
    """
    rot: np.ndarray = palm_rotation_matrix(hand)
                                                                       
    translation = model[0:3, 3].copy()
    rotated = rot @ model
    rotated[0:3, 3] = translation
    return rotated.astype(np.float32)


                                                                          
                                                   
                                                                          

def wrist_middle_finger_angle(hand: HandLandmarks) -> float:
    """Compute the 2-D angle (radians) of the wrist → middle-finger-MCP line.

    The angle is measured in the GL (x, y) plane using ``atan2``, giving a
    full $[-\\pi, \\pi]$ range.  This is used during GRAB to rotate the
    grabbed object proportionally to how the user tilts their hand.

    Parameters
    ----------
    hand :
        21-element landmark list for one hand.

    Returns
    -------
    float
        Angle in **radians** from the positive X-axis, counter-clockwise.
    """
    wrist: Landmark = hand[_WRIST]
    mid_mcp: Landmark = hand[_MIDDLE_MCP]

    dx: float = mid_mcp.gl_x - wrist.gl_x
    dy: float = mid_mcp.gl_y - wrist.gl_y
    return math.atan2(dy, dx)


def apply_pinch_rotation(
    model: np.ndarray,
    hand: HandLandmarks,
) -> np.ndarray:
    """Return a model matrix rotated around the Z-axis by the wrist→middle-finger angle.

    While an object is grabbed with a PINCH, the rotation is calculated
    from the angle of the line connecting the wrist (landmark 0) to the
    middle-finger base (landmark 9).  Only the Z-axis rotation is applied
    so the object "tilts" intuitively with the hand.

    Parameters
    ----------
    model :
        Current 4×4 float32 model matrix.
    hand :
        Landmark list for the controlling hand.

    Returns
    -------
    np.ndarray
        The rotated 4×4 model matrix.
    """
    angle: float = wrist_middle_finger_angle(hand)

                                    
    c: float = math.cos(angle)
    s: float = math.sin(angle)
    rot = np.eye(4, dtype=np.float32)
    rot[0, 0] = c
    rot[0, 1] = -s
    rot[1, 0] = s
    rot[1, 1] = c

                                   
    translation = model[0:3, 3].copy()
    rotated = rot @ model
    rotated[0:3, 3] = translation
    return rotated.astype(np.float32)


                                                                          
                        
                                                                          

class TwoHandScaler:
    """Track inter-hand distance to compute a uniform scale factor.

    Usage
    -----
    Call ``update()`` every frame with both hands.  When both hands are
    pinching the scaler records the *initial* distance; subsequent frames
    return ``current_distance / initial_distance`` as the scale factor.
    Call ``reset()`` (or pass non-pinching hands) to stop scaling.

    Parameters
    ----------
    min_scale :
        Lower clamp for the scale factor.
    max_scale :
        Upper clamp for the scale factor.
    """

    def __init__(
        self,
        min_scale: float = 0.2,
        max_scale: float = 5.0,
    ) -> None:
        self._min: float = min_scale
        self._max: float = max_scale
        self._initial_dist: Optional[float] = None

    def update(
        self,
        hand_a: HandLandmarks,
        hand_b: HandLandmarks,
        gesture_a: Gesture,
        gesture_b: Gesture,
    ) -> Optional[float]:
        """Return the scale factor, or *None* if both hands aren't pinching.

        Parameters
        ----------
        hand_a, hand_b :
            Landmark lists for each hand.
        gesture_a, gesture_b :
            Temporally-smoothed gesture for each hand.

        Returns
        -------
        float or None
            The clamped scale factor when both hands pinch; ``None`` otherwise.
        """
        both_pinching: bool = (
            gesture_a is Gesture.PINCH and gesture_b is Gesture.PINCH
        )

        if not both_pinching:
            self.reset()
            return None

        tip_a: Landmark = hand_a[_INDEX_TIP]
        tip_b: Landmark = hand_b[_INDEX_TIP]
        current_dist: float = HandDetector.get_distance(tip_a, tip_b, use_pixel=True)

        if self._initial_dist is None:
                                             
            self._initial_dist = current_dist if current_dist > 1e-3 else 1.0
            return 1.0

        raw: float = current_dist / self._initial_dist
        return max(self._min, min(self._max, raw))

    def reset(self) -> None:
        """Forget the initial distance (called when scaling ends)."""
        self._initial_dist = None

    def __repr__(self) -> str:
        active: str = "active" if self._initial_dist is not None else "idle"
        return f"TwoHandScaler({active}, range=[{self._min}, {self._max}])"


                                                                          
                                                              
                                                                          

def build_model_matrix(
    position: np.ndarray | Tuple[float, float, float],
    scale: float = 1.0,
    rotation: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose a 4×4 model matrix from T · R · S components.

    Parameters
    ----------
    position :
        ``(x, y, z)`` world-space translation.
    scale :
        Uniform scale factor.
    rotation :
        Optional 4×4 rotation matrix.  Identity if *None*.

    Returns
    -------
    np.ndarray
        4×4 float32 model matrix.
    """
    p = np.asarray(position, dtype=np.float32).ravel()

    t = np.eye(4, dtype=np.float32)
    t[0, 3] = p[0]
    t[1, 3] = p[1]
    t[2, 3] = p[2]

    s = np.eye(4, dtype=np.float32)
    s[0, 0] = scale
    s[1, 1] = scale
    s[2, 2] = scale

    r: np.ndarray = rotation if rotation is not None else np.eye(4, dtype=np.float32)

    return (t @ r @ s).astype(np.float32)


                                                                          
                             
                                                                          

                                                                             
_FOCUS_CENTRE: np.ndarray = np.array([0.0, 0.0, -1.5], dtype=np.float32)
                                                                      
_FOCUS_SCALE_BOOST: float = 1.35
                                                                                    
_FOCUS_ENTER_SPEED: float = 0.12


class FocusTransform:
    """Manages the smooth entry/exit animation and locked position for Focus Mode.

    During Focus Mode the object:

    1. **Translates** smoothly to the scene centre (``_FOCUS_CENTRE``).
    2. **Scales up** by ``_FOCUS_SCALE_BOOST``.
    3. **Rotation** is supplied externally by :class:`FocusModeController`
       and written into the model matrix here.

    The class tracks the object's *pre-focus* position so it can be
    restored when Focus Mode ends.

    Usage
    -----
        ft = FocusTransform()
        ft.enter(current_model_matrix)

        # Each frame:
        model = ft.apply(model, rotation_4x4, dt)

        # On exit:
        model = ft.exit(model)   # returns matrix with restored position
    """

    def __init__(
        self,
        centre: np.ndarray = _FOCUS_CENTRE,
        scale_boost: float = _FOCUS_SCALE_BOOST,
        enter_speed: float = _FOCUS_ENTER_SPEED,
    ) -> None:
        self._centre: np.ndarray = np.asarray(centre, dtype=np.float32)
        self._scale_boost: float = scale_boost
        self._enter_speed: float = enter_speed

        self._pre_focus_pos: Optional[np.ndarray] = None                        
        self._pre_focus_scale: float = 1.0                                       
        self._active: bool = False
        self._current_pos: Optional[np.ndarray] = None                        

                                                                          
               
                                                                          

    def enter(self, model: np.ndarray) -> None:
        """Record the object's current state before entering Focus Mode.

        Parameters
        ----------
        model :
            The object's current 4×4 model matrix.
        """
                                                             
        self._pre_focus_pos = model[0:3, 3].copy()
                                                                  
        sx = float(np.linalg.norm(model[0:3, 0]))
        sy = float(np.linalg.norm(model[0:3, 1]))
        self._pre_focus_scale = (sx + sy) * 0.5
        self._current_pos = self._pre_focus_pos.copy()
        self._active = True

    def exit(self, model: np.ndarray) -> np.ndarray:
        """Restore the pre-focus position/scale and deactivate.

        Parameters
        ----------
        model :
            The object's current (focus-mode) 4×4 model matrix.

        Returns
        -------
        np.ndarray
            Model matrix with the original position and scale restored.
        """
        if self._pre_focus_pos is None:
            self._active = False
            return model

        restored = model.copy()
        restored[0:3, 3] = self._pre_focus_pos

                                                               
        for col in range(3):
            col_len = float(np.linalg.norm(restored[0:3, col]))
            if col_len > 1e-8:
                restored[0:3, col] = (
                    restored[0:3, col] / col_len * self._pre_focus_scale
                )

        self._active = False
        self._current_pos = None
        return restored.astype(np.float32)

                                                                          
                           
                                                                          

    def apply(
        self,
        model: np.ndarray,
        rotation: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Apply the focus-mode transform to *model*.

        Translation is smoothly lerped toward the focus centre.
        Scale is set to ``original_scale × scale_boost``.
        Rotation is taken from *rotation* (produced by FocusModeController).

        Parameters
        ----------
        model :
            Current 4×4 model matrix (position will be overridden).
        rotation :
            4×4 rotation matrix from :class:`FocusModeController`.
        dt :
            Frame delta time in seconds.

        Returns
        -------
        np.ndarray
            New 4×4 model matrix with focus-mode transforms applied.
        """
        if not self._active or self._current_pos is None:
            return model

                                         
        alpha: float = min(1.0, self._enter_speed * (1.0 + dt * 60.0) * 0.5)
        self._current_pos = (
            self._current_pos + alpha * (self._centre - self._current_pos)
        ).astype(np.float32)

        boosted_scale: float = self._pre_focus_scale * self._scale_boost

                                        
        t = np.eye(4, dtype=np.float32)
        t[0, 3] = self._current_pos[0]
        t[1, 3] = self._current_pos[1]
        t[2, 3] = self._current_pos[2]

        s = np.eye(4, dtype=np.float32)
        s[0, 0] = boosted_scale
        s[1, 1] = boosted_scale
        s[2, 2] = boosted_scale

        return (t @ rotation @ s).astype(np.float32)

                                                                          
                
                                                                          

    @property
    def is_active(self) -> bool:
        """``True`` while Focus Mode transform is engaged."""
        return self._active

    @property
    def pre_focus_scale(self) -> float:
        """The object scale saved when focus was entered (safe external read)."""
        return self._pre_focus_scale if self._pre_focus_scale is not None else 1.0

    def __repr__(self) -> str:
        return (
            f"FocusTransform(active={self._active}, "
            f"boost={self._scale_boost:.2f}, "
            f"pre_pos={self._pre_focus_pos})"
        )