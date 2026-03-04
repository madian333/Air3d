"""
Spatial UI overlays — 3-D "billboard" labels that float next to selected objects.

When a ``SceneObject`` is selected, a small translucent panel is rendered in
the webcam image at the **screen-space projection** of the object's world
position.  The panel displays live Scale and Rotation values, giving the
user an **Augmented-Reality** heads-up display.

Billboard behaviour
-------------------
The label is drawn purely in 2-D (OpenCV) after projecting the 3-D anchor
point.  This means it automatically "faces" the camera regardless of object
orientation — classic billboard rendering without an extra OpenGL pass.

Projection pipeline
-------------------
``world_to_screen(pos3d, view, proj, viewport_w, viewport_h)`` performs the
standard Model→View→Projection→NDC→Screen transform, returning integer
``(px, py)`` pixel coordinates.  Points behind the camera are clipped.

Example
-------
    from src.ui.overlays import SpatialOverlay

    overlay = SpatialOverlay()
    overlay.draw(frame, selected_obj, view, proj, frame_w, frame_h)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np


                                                                          
                    
                                                                          

def world_to_screen(
    world_pos: np.ndarray,
    view: np.ndarray,
    proj: np.ndarray,
    vp_w: int,
    vp_h: int,
) -> Optional[Tuple[int, int]]:
    """Project a 3-D world point to 2-D screen pixel coordinates.

    Returns ``(px, py)`` in OpenCV image space (top-left origin), or
    ``None`` if the point is behind the camera.

    Parameters
    ----------
    world_pos :
        ``(3,)`` float32 world-space position.
    view :
        4×4 view matrix (row-major, as used by the renderer).
    proj :
        4×4 perspective projection matrix.
    vp_w, vp_h :
        Viewport dimensions in pixels.
    """
                             
    p = np.array([*world_pos, 1.0], dtype=np.float32)

                       
    clip = proj @ view @ p
    w = clip[3]

                                
    if w <= 0.001:
        return None

                        
    ndc_x = clip[0] / w
    ndc_y = clip[1] / w

                                                                  
    px = int((ndc_x * 0.5 + 0.5) * vp_w)
    py = int((1.0 - (ndc_y * 0.5 + 0.5)) * vp_h)

    return (px, py)


                                                                          
                
                                                                          

_PANEL_BG: Tuple[int, int, int] = (40, 40, 40)
_PANEL_BORDER: Tuple[int, int, int] = (120, 200, 255)
_TEXT_WHITE: Tuple[int, int, int] = (230, 230, 230)
_TEXT_CYAN: Tuple[int, int, int] = (255, 220, 100)
_TEXT_DIM: Tuple[int, int, int] = (160, 160, 160)


                                                                          
                                              
                                                                          

def _rotation_to_euler_deg(rot: Optional[np.ndarray]) -> Tuple[float, float, float]:
    """Extract approximate XYZ Euler angles from a 4×4 rotation matrix.

    Returns ``(rx, ry, rz)`` in degrees.  Falls back to ``(0, 0, 0)``
    when *rot* is ``None`` or identity.
    """
    if rot is None:
        return (0.0, 0.0, 0.0)

                    
    r = rot[:3, :3]

                                          
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        rx = math.atan2(r[2, 1], r[2, 2])
        ry = math.atan2(-r[2, 0], sy)
        rz = math.atan2(r[1, 0], r[0, 0])
    else:
        rx = math.atan2(-r[1, 2], r[1, 1])
        ry = math.atan2(-r[2, 0], sy)
        rz = 0.0

    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


                                                                          
                          
                                                                          

class SpatialOverlay:
    """Draws floating AR-style panels next to selected objects.

    Call ``draw()`` once per frame after the 2-D skeleton / HUD pass but
    before the frame is sent to the OpenGL background texture.
    """

                  
    _PANEL_W: int = 180
    _PANEL_H: int = 80
    _LINE_H: int = 16
    _OFFSET_X: int = 30                                        
    _OFFSET_Y: int = -40                                    

    def draw(
        self,
        frame: np.ndarray,
        selected_obj: object | None,
        view: np.ndarray,
        proj: np.ndarray,
    ) -> None:
        """Render a spatial label next to *selected_obj* on *frame*.

        Parameters
        ----------
        frame :
            BGR ``uint8`` webcam image (modified in-place).
        selected_obj :
            A ``SceneObject`` (must have ``.display_position``, ``.scale``,
            ``.rotation``).  ``None`` → nothing drawn.
        view, proj :
            Camera matrices for world→screen projection.
        """
        if selected_obj is None:
            return

        fh, fw = frame.shape[:2]
        anchor = world_to_screen(
            selected_obj.display_position, view, proj, fw, fh,
        )
        if anchor is None:
            return

        ax, ay = anchor

                                                 
        px = max(4, min(ax + self._OFFSET_X, fw - self._PANEL_W - 4))
        py = max(4, min(ay + self._OFFSET_Y, fh - self._PANEL_H - 4))

                                               
        panel_cx = px + self._PANEL_W // 2
        panel_cy = py + self._PANEL_H // 2
        cv2.line(frame, (ax, ay), (panel_cx, panel_cy), _PANEL_BORDER, 1, cv2.LINE_AA)

                                           
        roi = frame[py : py + self._PANEL_H, px : px + self._PANEL_W]
        bg = np.full_like(roi, _PANEL_BG)
        cv2.addWeighted(bg, 0.70, roi, 0.30, 0, dst=roi)

                
        cv2.rectangle(frame, (px, py),
                       (px + self._PANEL_W - 1, py + self._PANEL_H - 1),
                       _PANEL_BORDER, 1, cv2.LINE_AA)

                              
        tx = px + 6
        ty = py + 14

                          
        obj_id = getattr(selected_obj, "id", "?")
        cv2.putText(frame, f"Object #{obj_id}", (tx, ty),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.38, _TEXT_CYAN, 1, cv2.LINE_AA)
        ty += self._LINE_H

               
        scale = getattr(selected_obj, "scale", 1.0)
        cv2.putText(frame, f"Scale: {scale:.2f}x", (tx, ty),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.36, _TEXT_WHITE, 1, cv2.LINE_AA)
        ty += self._LINE_H

                          
        rotation = getattr(selected_obj, "rotation", None)
        rx, ry, rz = _rotation_to_euler_deg(rotation)
        cv2.putText(
            frame,
            f"Rot: {rx:+.0f} {ry:+.0f} {rz:+.0f}",
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, _TEXT_WHITE, 1, cv2.LINE_AA,
        )
        ty += self._LINE_H

                  
        pos = getattr(selected_obj, "display_position", None)
        if pos is not None:
            cv2.putText(
                frame,
                f"Pos: {pos[0]:+.1f} {pos[1]:+.1f} {pos[2]:+.1f}",
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, _TEXT_DIM, 1, cv2.LINE_AA,
            )


                                                                          
                             
                                                                          

                                                                         
                                                                              
_EXPORT_BG: Tuple[int, int, int] = (50, 40, 15)                        
_EXPORT_BORDER: Tuple[int, int, int] = (230, 200, 0)                  
_EXPORT_TEXT: Tuple[int, int, int] = (230, 220, 80)                       


class ExportNotification:
    """Draws a timed 'EXPORTED' banner on the webcam frame.

    Usage::

        notif = ExportNotification()
        notif.trigger("air3d_scene_20260226.obj", export_type="SCENE")
        # … each frame:
        notif.draw(frame)
    """

    _DURATION: float = 2.5                                     

    def __init__(self) -> None:
        self._active: bool = False
        self._start_time: float = 0.0
        self._filename: str = ""
        self._export_type: str = ""                        

                                                                          
                
                                                                          

    def trigger(self, filename: str, export_type: str = "SCENE") -> None:
        """Activate the notification banner.

        Parameters
        ----------
        filename :
            Name of the exported file to display.
        export_type :
            ``"OBJECT"`` or ``"SCENE"`` — changes the header text.
        """
        import time
        self._active = True
        self._start_time = time.perf_counter()
        self._filename = filename
        self._export_type = export_type.upper()

    def draw(self, frame: np.ndarray) -> None:
        """Render the banner if active.  Call once per frame."""
        if not self._active:
            return

        import time
        elapsed = time.perf_counter() - self._start_time
        if elapsed >= self._DURATION:
            self._active = False
            return

        fh, fw = frame.shape[:2]
        t = elapsed / self._DURATION

                                   
        alpha = 1.0 if t < 0.7 else max(0.0, 1.0 - (t - 0.7) / 0.3)

                                                                      
        banner_h = 56
        banner_y = fh // 2 - banner_h // 2 - 130                              
        banner_y = max(4, banner_y)

        roi = frame[banner_y : banner_y + banner_h, 0 : fw]
        if roi.size > 0:
            bg = np.full_like(roi, _EXPORT_BG)
            blend = max(0.15, 0.60 * alpha)
            cv2.addWeighted(bg, blend, roi, 1.0 - blend, 0, dst=roi)

                                  
        import math
        pulse = 0.5 + 0.5 * math.sin(elapsed * 9.0)
        bv = int(180 + 75 * pulse * alpha)
        border_clr = (bv, int(bv * 0.85), 0)
        cv2.rectangle(
            frame,
            (0, banner_y),
            (fw - 1, banner_y + banner_h - 1),
            border_clr, 2,
        )

                               
        header = (
            f"\u2B07 {self._export_type} EXPORTED"
            if self._export_type
            else "\u2B07 EXPORTED"
        )
        (hw, hh), _ = cv2.getTextSize(
            header, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2,
        )
        hx = (fw - hw) // 2
        hy = banner_y + hh + 8
        txt_a = int(255 * alpha)
        cv2.putText(
            frame, header, (hx, hy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (min(255, int(_EXPORT_TEXT[0] * alpha)),
             min(255, int(_EXPORT_TEXT[1] * alpha)),
             min(255, int(_EXPORT_TEXT[2] * alpha))),
            2, cv2.LINE_AA,
        )

                                                    
        (nw, nh), _ = cv2.getTextSize(
            self._filename, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1,
        )
        nx = (fw - nw) // 2
        ny = hy + nh + 8
        dim = max(0.4, alpha * 0.85)
        cv2.putText(
            frame, self._filename, (nx, ny),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (int(200 * dim), int(200 * dim), int(200 * dim)),
            1, cv2.LINE_AA,
        )


                                                                          
                                                                          


                                                                
                                                                   
_IMPORT_BG: tuple = (20, 50, 30)                          
_IMPORT_BORDER: tuple = (60, 220, 120)                        
_IMPORT_TEXT: tuple = (80, 255, 160)                        


# Electric Cyan color for import notifications (distinct from merge/split)
_IMPORT_ELECTRIC_CYAN_BG: tuple = (10, 40, 50)
_IMPORT_ELECTRIC_CYAN_BORDER: tuple = (0, 255, 255)  # Pure cyan
_IMPORT_ELECTRIC_CYAN_TEXT: tuple = (0, 255, 255)


class ImportNotification:
    """Draws a timed 'IMPORTED' banner on the webcam frame.

    Usage::

        notif = ImportNotification()
        notif.trigger("my_model.obj", count=2)
        # … each frame:
        notif.draw(frame)
    """

    _DURATION: float = 2.5                                     

    def __init__(self, use_electric_cyan: bool = False) -> None:
        """Initialize the import notification.
        
        Parameters
        ----------
        use_electric_cyan : bool
            If True, use Electric Cyan color scheme (for runtime imports).
            If False, use standard green color scheme (for startup imports).
        """
        self._active: bool = False
        self._start_time: float = 0.0
        self._filename: str = ""
        self._count: int = 1
        self._use_electric_cyan: bool = use_electric_cyan

    def trigger(self, filename: str, count: int = 1, use_electric_cyan: bool = False) -> None:
        """Activate the import notification banner.
        
        Parameters
        ----------
        filename : str
            Name of the imported file.
        count : int
            Number of files imported.
        use_electric_cyan : bool
            If True, use Electric Cyan color scheme.
        """
        import time
        self._active = True
        self._start_time = time.perf_counter()
        self._filename = filename
        self._count = max(1, count)
        self._use_electric_cyan = use_electric_cyan

    def draw(self, frame: np.ndarray) -> None:
        """Render the banner if active.  Call once per frame."""
        if not self._active:
            return

        import time, math
        elapsed = time.perf_counter() - self._start_time
        if elapsed >= self._DURATION:
            self._active = False
            return

        fh, fw = frame.shape[:2]
        t = elapsed / self._DURATION
        alpha = 1.0 if t < 0.7 else max(0.0, 1.0 - (t - 0.7) / 0.3)

                                                                     
        banner_h = 56
        banner_y = max(4, fh // 2 - banner_h // 2 - 200)

        roi = frame[banner_y : banner_y + banner_h, 0 : fw]
        if roi.size > 0:
            bg_color = _IMPORT_ELECTRIC_CYAN_BG if self._use_electric_cyan else _IMPORT_BG
            bg = np.full_like(roi, bg_color)
            blend = max(0.15, 0.60 * alpha)
            cv2.addWeighted(bg, blend, roi, 1.0 - blend, 0, dst=roi)

        # Border color based on mode
        pulse = 0.5 + 0.5 * math.sin(elapsed * 9.0)
        if self._use_electric_cyan:
            # Electric Cyan pulsing
            cv_val = int(200 + 55 * pulse * alpha)
            border_color = (0, cv_val, cv_val)
        else:
            # Standard green pulsing
            bv = int(60 + 160 * pulse * alpha)
            gv = int(180 + 75 * pulse * alpha)
            border_color = (bv, gv, int(bv * 0.5))
        cv2.rectangle(frame, (0, banner_y), (fw - 1, banner_y + banner_h - 1),
                      border_color, 2)

        # Text color based on mode
        header = (
            f"\u2B06 IMPORTED: {self._filename}"
            if self._use_electric_cyan
            else f"\u2B06 IMPORTED  "
                 f"({self._count} file{'s' if self._count != 1 else ''})"
        )
        (hw, hh), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        hx = (fw - hw) // 2
        hy = banner_y + hh + 8
        
        if self._use_electric_cyan:
            text_color = (
                int(_IMPORT_ELECTRIC_CYAN_TEXT[0] * alpha),
                int(_IMPORT_ELECTRIC_CYAN_TEXT[1] * alpha),
                int(_IMPORT_ELECTRIC_CYAN_TEXT[2] * alpha),
            )
        else:
            text_color = (
                int(_IMPORT_TEXT[0] * alpha),
                min(255, int(_IMPORT_TEXT[1] * alpha)),
                int(_IMPORT_TEXT[2] * alpha),
            )
        cv2.putText(
            frame, header, (hx, hy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.68,
            text_color,
            2, cv2.LINE_AA,
        )

        # Only show filename separately if not using electric cyan (already in header)
        if not self._use_electric_cyan:
            (nw, nh), _ = cv2.getTextSize(
                self._filename, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            nx = (fw - nw) // 2
            ny = hy + nh + 8
            dim = max(0.4, alpha * 0.85)
            cv2.putText(
                frame, self._filename, (nx, ny),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                (int(200 * dim), int(200 * dim), int(200 * dim)),
                1, cv2.LINE_AA,
            )