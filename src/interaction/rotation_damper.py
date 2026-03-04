"""
Quaternion-based rotation damper — provides smooth, weighted rotation with inertia.

Instead of directly assigning palm orientation to the object, this module
interpolates via *spherical linear interpolation* (slerp) and adds angular
velocity damping so the object feels like it has physical mass when rotated.

Key features
------------
* **Motion damping**: Small sensitivity factor blended with exponential smoothing
  prevents jitter from noisy hand tracking.
* **Angular momentum**: When the hand stops rotating, the object continues
  with a decaying angular velocity for a natural "weight" feel.
* **Dead-zone**: Tiny orientation changes below a configurable threshold
  are ignored, eliminating micro-jitter at rest.

Usage
-----
    damper = RotationDamper()
    # Each frame:
    smoothed_rot = damper.update(raw_palm_rotation_4x4, dt)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


                                                                          
                                            
                                                                          

def _mat3_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert a 3×3 rotation matrix to a unit quaternion ``(w, x, y, z)``."""
    r = m[:3, :3] if m.shape[0] >= 4 else m
    trace = r[0, 0] + r[1, 1] + r[2, 2]

    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return (q / n).astype(np.float32) if n > 1e-8 else np.array([1, 0, 0, 0], dtype=np.float32)


def _quat_to_mat4(q: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion ``(w, x, y, z)`` to a 4×4 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions."""
    dot = float(np.dot(q0, q1))

                          
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    dot = min(dot, 1.0)

    if dot > 0.9995:
                                                   
        result = q0 + t * (q1 - q0)
        n = np.linalg.norm(result)
        return (result / n).astype(np.float32) if n > 1e-8 else q0

    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)

    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0

    result = s0 * q0 + s1 * q1
    n = np.linalg.norm(result)
    return (result / n).astype(np.float32) if n > 1e-8 else q0


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions (w, x, y, z)."""
    aw, ax, ay, az = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bw, bx, by, bz = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float32)


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return the conjugate (inverse for unit quaternions)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float32)


def _quat_angle(q: np.ndarray) -> float:
    """Return the rotation angle (radians) of a unit quaternion."""
    w = min(1.0, max(-1.0, float(q[0])))
    return 2.0 * math.acos(abs(w))


                                                                          
                
                                                                          

class RotationDamper:
    """Provides physically-weighted rotation smoothing with momentum.

    Parameters
    ----------
    sensitivity :
        How aggressively the object tracks the hand (0 = frozen, 1 = raw).
        Values around 0.15–0.35 give a nice "weighted" feel.
    momentum_decay :
        Per-second exponential decay of angular velocity (0 = instant stop,
        0.95 = glides a long time).
    dead_zone_rad :
        Minimum angular change (radians) before rotation is applied.
        Helps eliminate micro-jitter at rest.
    max_angular_speed :
        Clamp on radians-per-second to prevent wild spins from tracking
        glitches.
    """

    def __init__(
        self,
        sensitivity: float = 0.25,
        momentum_decay: float = 0.85,
        dead_zone_rad: float = 0.02,
        max_angular_speed: float = 6.0,
    ) -> None:
        self.sensitivity = sensitivity
        self.momentum_decay = momentum_decay
        self.dead_zone_rad = dead_zone_rad
        self.max_angular_speed = max_angular_speed

                        
        self._current_quat: np.ndarray = np.array([1, 0, 0, 0], dtype=np.float32)
        self._prev_target_quat: Optional[np.ndarray] = None
        self._angular_velocity: np.ndarray = np.array([0, 0, 0], dtype=np.float32)                
        self._initialized: bool = False

    def reset(self) -> None:
        """Reset all state — call when the user releases the object."""
        self._current_quat = np.array([1, 0, 0, 0], dtype=np.float32)
        self._prev_target_quat = None
        self._angular_velocity = np.zeros(3, dtype=np.float32)
        self._initialized = False

    def update(
        self,
        target_rotation: Optional[np.ndarray],
        dt: float,
        *,
        current_rotation: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute the next smoothed rotation matrix.

        Parameters
        ----------
        target_rotation :
            Raw 4×4 rotation matrix from palm tracking.  Pass ``None``
            to let the object coast on momentum.
        dt :
            Frame delta time in seconds.
        current_rotation :
            The object's current 4×4 rotation (used for initialisation).

        Returns
        -------
        np.ndarray
            Smoothed 4×4 rotation matrix.
        """
        if dt <= 0:
            dt = 1e-3

                                                                     
        if not self._initialized:
            if current_rotation is not None:
                self._current_quat = _mat3_to_quat(current_rotation)
            self._initialized = True

        if target_rotation is not None:
            target_quat = _mat3_to_quat(target_rotation)

                                  
            if float(np.dot(self._current_quat, target_quat)) < 0:
                target_quat = -target_quat

                                   
            delta_angle = _quat_angle(
                _quat_multiply(_quat_conjugate(self._current_quat), target_quat)
            )

                                              
            if delta_angle < self.dead_zone_rad:
                                   
                self._apply_momentum(dt)
                return _quat_to_mat4(self._current_quat)

                                                  
            effective_t = min(1.0, self.sensitivity * (1.0 + dt * 60.0) * 0.5)
            new_quat = _quat_slerp(self._current_quat, target_quat, effective_t)

                                                   
            if self._prev_target_quat is not None and dt > 1e-6:
                delta_q = _quat_multiply(
                    _quat_conjugate(self._prev_target_quat), target_quat
                )
                angle = _quat_angle(delta_q)
                                     
                speed = min(angle / dt, self.max_angular_speed)
                                          
                axis = np.array([delta_q[1], delta_q[2], delta_q[3]], dtype=np.float32)
                axis_len = float(np.linalg.norm(axis))
                if axis_len > 1e-8:
                    axis = axis / axis_len
                    self._angular_velocity = axis * speed
                else:
                    self._angular_velocity *= self.momentum_decay ** (dt * 60.0)

            self._prev_target_quat = target_quat.copy()
            self._current_quat = new_quat

        else:
                                                       
            self._apply_momentum(dt)

        return _quat_to_mat4(self._current_quat)

    def _apply_momentum(self, dt: float) -> None:
        """Apply decaying angular velocity to current rotation."""
        speed = float(np.linalg.norm(self._angular_velocity))
        if speed < 0.01:
            self._angular_velocity = np.zeros(3, dtype=np.float32)
            return

        axis = self._angular_velocity / speed
        angle = speed * dt

                                                         
        half = angle * 0.5
        s = math.sin(half)
        delta_q = np.array([
            math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s
        ], dtype=np.float32)

        self._current_quat = _quat_multiply(delta_q, self._current_quat)
        n = np.linalg.norm(self._current_quat)
        if n > 1e-8:
            self._current_quat = (self._current_quat / n).astype(np.float32)

               
        decay = self.momentum_decay ** (dt * 60.0)
        self._angular_velocity = (self._angular_velocity * decay).astype(np.float32)

    @property
    def current_matrix(self) -> np.ndarray:
        """The current smoothed rotation as a 4×4 matrix."""
        return _quat_to_mat4(self._current_quat)

    def __repr__(self) -> str:
        speed = float(np.linalg.norm(self._angular_velocity))
        return (
            f"RotationDamper(sens={self.sensitivity:.2f}, "
            f"momentum={self.momentum_decay:.2f}, "
            f"angular_speed={speed:.2f} rad/s)"
        )


                                                                          
                     
                                                                          

                                                                
                                                                        
                                                   
_FOCUS_AXES: dict[str, np.ndarray] = {
    'horizontal':  np.array([0.0, 1.0, 0.0], dtype=np.float32),           
    'vertical':    np.array([1.0, 0.0, 0.0], dtype=np.float32),             
    'diagonal_a':  np.array([0.7071, 0.7071, 0.0], dtype=np.float32),       
    'diagonal_b':  np.array([0.7071, -0.7071, 0.0], dtype=np.float32),       
}

                                                                         
_FOCUS_SENSITIVITY: float = math.pi * 2.5                               


class FocusModeController:
    """Axis-locked rotation for Focus Mode.

    When the user enters Focus Mode the object is conceptually pinned at
    the scene centre.  The hand acts as a **slider** along one of four
    locked axes.  Moving the hand along the axis rotates the object around
    that axis; moving perpendicular has no effect.

    The controller accumulates rotation as a quaternion and exposes the
    result as a 4×4 matrix, exactly like :class:`RotationDamper`.

    Parameters
    ----------
    sensitivity :
        Radians of rotation per GL unit of hand travel.  Defaults to
        ``π × 2.5`` so a hand sweep of ~0.8 units gives a full 360°.
    smoothing :
        SLERP ``t`` factor per frame for smoothing jitter (0 = frozen,
        1 = raw).  Applied with exponential scaling against frame rate.

    Usage
    -----
        focus = FocusModeController()
        focus.enter(current_rotation_4x4)

        # Each frame while in FOCUS:
        mat = focus.update(hand_gl_x, hand_gl_y, axis_name, dt)

        # On exit:
        focus.exit()
    """

    def __init__(
        self,
        sensitivity: float = _FOCUS_SENSITIVITY,
        smoothing: float = 0.20,
    ) -> None:
        self.sensitivity: float = sensitivity
        self.smoothing: float = smoothing

        self._current_quat: np.ndarray = np.array([1, 0, 0, 0], dtype=np.float32)
        self._target_quat: np.ndarray = np.array([1, 0, 0, 0], dtype=np.float32)
        self._prev_hand: Optional[Tuple[float, float]] = None
        self._active: bool = False

                                                                          
               
                                                                          

    def enter(self, current_rotation: Optional[np.ndarray] = None) -> None:
        """Called once when FOCUS mode is activated.

        Parameters
        ----------
        current_rotation :
            The object's current 4×4 rotation matrix so we can continue
            from its existing orientation rather than snapping to identity.
        """
        if current_rotation is not None:
            self._current_quat = _mat3_to_quat(current_rotation)
        else:
            self._current_quat = np.array([1, 0, 0, 0], dtype=np.float32)
        self._target_quat = self._current_quat.copy()
        self._prev_hand = None
        self._active = True

    def exit(self) -> None:
        """Called when leaving FOCUS mode."""
        self._prev_hand = None
        self._active = False

                                                                          
                      
                                                                          

    def update(
        self,
        hand_x: float,
        hand_y: float,
        axis_name: str,
        dt: float,
    ) -> np.ndarray:
        """Compute the next rotation matrix for the focused object.

        Parameters
        ----------
        hand_x, hand_y :
            Current GL-space hand position (typically from the index-
            finger tip or palm centre, range roughly −1 … +1).
        axis_name :
            One of ``'horizontal'``, ``'vertical'``, ``'diagonal_a'``,
            ``'diagonal_b'``.
        dt :
            Frame delta time in seconds.

        Returns
        -------
        np.ndarray
            4×4 float32 rotation matrix.
        """
        if dt <= 0:
            dt = 1e-3

        axis_vec: np.ndarray = _FOCUS_AXES.get(
            axis_name, _FOCUS_AXES['horizontal']
        )

        if self._prev_hand is not None:
            px, py = self._prev_hand
            dx: float = hand_x - px
            dy: float = hand_y - py

                                                                               
                                                             
            projection: float = dx * float(axis_vec[0]) + dy * float(axis_vec[1])
            angle: float = projection * self.sensitivity

            if abs(angle) > 1e-5:
                                                                             
                half: float = angle * 0.5
                s: float = math.sin(half)
                delta_q = np.array([
                    math.cos(half),
                    axis_vec[0] * s,
                    axis_vec[1] * s,
                    axis_vec[2] * s,
                ], dtype=np.float32)
                self._target_quat = _quat_multiply(delta_q, self._target_quat)
                                              
                n: float = float(np.linalg.norm(self._target_quat))
                if n > 1e-8:
                    self._target_quat = (self._target_quat / n).astype(np.float32)

        self._prev_hand = (hand_x, hand_y)

                                                    
        effective_t: float = min(1.0, self.smoothing * (1.0 + dt * 60.0) * 0.5)
        if float(np.dot(self._current_quat, self._target_quat)) < 0:
            self._target_quat = -self._target_quat
        self._current_quat = _quat_slerp(
            self._current_quat, self._target_quat, effective_t
        )

        return _quat_to_mat4(self._current_quat)

                                                                          
                
                                                                          

    @property
    def current_matrix(self) -> np.ndarray:
        """The current focus rotation as a 4×4 matrix."""
        return _quat_to_mat4(self._current_quat)

    @property
    def is_active(self) -> bool:
        """``True`` while Focus Mode is engaged."""
        return self._active

    def __repr__(self) -> str:
        return (
            f"FocusModeController(active={self._active}, "
            f"sensitivity={self.sensitivity:.2f})"
        )