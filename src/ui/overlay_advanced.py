"""
Advanced HUD overlay — premium glassmorphism UI for Air3D.

All drawing is done via OpenCV on the webcam BGR frame.
"""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from src.gestures.classifier import Gesture
from src.interaction.state_machine import InteractionState
from src.interaction.tools import AppMode, PrimitiveType, ToolMode


                                                                          
                                        
                                                                          

_DARK_BG       = (18, 18, 28)
_PANEL_BG      = (25, 28, 40)
_GLASS_BG      = (35, 38, 55)

_CYAN          = (255, 220, 60)
_CYAN_DIM      = (140, 110, 30)
_GREEN_NEON    = (80, 255, 120)
_ORANGE        = (40, 140, 255)
_PURPLE        = (220, 80, 180)
_PINK          = (160, 80, 255)
_YELLOW        = (50, 230, 255)
_WHITE         = (240, 240, 255)
_WHITE_DIM     = (120, 125, 145)

_APP_MODE_COLORS = {
    AppMode.VIEW: (50, 210, 255),
    AppMode.EDIT: (255, 210, 60),
}

_MODE_COLORS = {
    ToolMode.OBJECT:  (40, 160, 255),
    ToolMode.MERGE:   (80, 255, 120),
    ToolMode.BUILD:   (220, 80, 255),
    ToolMode.UNMERGE: (60, 60, 230),
}

_MODE_LABELS = {
    ToolMode.OBJECT:  ("1", "OBJECT"),
    ToolMode.MERGE:   ("2", "MERGE"),
    ToolMode.BUILD:   ("3", "BUILD"),
    ToolMode.UNMERGE: ("4", "SPLIT"),
}

_PRIMITIVE_LABELS = {
    PrimitiveType.CUBE:     "Cube",
    PrimitiveType.SPHERE:   "Sphere",
    PrimitiveType.CYLINDER: "Cylinder",
    PrimitiveType.PYRAMID:  "Pyramid",
    PrimitiveType.PLANE:    "Plane",
}

_AXIS_LABELS = [
    ('horizontal', 'H  Horizontal', 0),
    ('vertical',   'V  Vertical',   90),
    ('diagonal_a', 'D1 Diag  /',    45),
    ('diagonal_b', 'D2 Diag  \\',   135),
]

_AXIS_COLORS = {
    'horizontal':  (255, 220, 60),
    'vertical':    (80, 255, 170),
    'diagonal_a':  (50, 200, 255),
    'diagonal_b':  (200, 100, 255),
}


                                                                          
                 
                                                                          

def _blend_rect(frame, x1, y1, x2, y2, color, alpha):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(frame.shape[1]-1, int(x2)), min(frame.shape[0]-1, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    bg = np.full_like(roi, color)
    cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0, dst=roi)


def _glow_text(frame, text, pos, scale, color, thickness=1, glow_r=2):
    gc = tuple(max(0, int(c * 0.30)) for c in color)
    # Single shadow pass instead of 8 surrounding glow passes — ~77% fewer putText calls.
    cv2.putText(frame, text, (pos[0]+glow_r, pos[1]+glow_r),
                cv2.FONT_HERSHEY_SIMPLEX, scale, gc, thickness+1, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def _corner_rect(frame, x1, y1, x2, y2, color, thickness=1, clen=12):
    segs = [
        ((x1, y1+clen), (x1, y1), (x1+clen, y1)),
        ((x2-clen, y1), (x2, y1), (x2, y1+clen)),
        ((x2, y2-clen), (x2, y2), (x2-clen, y2)),
        ((x1+clen, y2), (x1, y2), (x1, y2-clen)),
    ]
    for p0, p1, p2 in segs:
        cv2.line(frame, p0, p1, color, thickness, cv2.LINE_AA)
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def _scanlines(frame, x1, y1, x2, y2, alpha=0.06):
    # Stride 8 instead of 4 — half the iterations, barely visible difference.
    for y in range(int(y1), min(int(y2), frame.shape[0]), 8):
        roi = frame[y:min(y+1, int(y2)), int(x1):int(x2)]
        if roi.size > 0:
            cv2.addWeighted(np.zeros_like(roi), alpha, roi, 1.0-alpha, 0, dst=roi)


                                                                          
             
                                                                          

class AdvancedHUD:
    """Draws the premium tool-mode toolbar and context panels."""

    _BAR_H  = 58
    _CELL_W = 108

    def draw(
        self,
        frame: np.ndarray,
        tool_mode: ToolMode,
        gesture: Gesture,
        primitive: PrimitiveType,
        state: InteractionState,
        *,
        app_mode: AppMode = AppMode.VIEW,
        selected_id: Optional[int] = None,
        num_objects: int = 0,
        total_verts: int = 0,
        total_faces: int = 0,
        focus_active: bool = False,
        focus_axis: Optional[str] = None,
    ) -> None:
        fh, fw = frame.shape[:2]
        t = time.perf_counter()

        self._draw_vignette(frame, fw, fh)
        self._draw_app_mode_badge(frame, fw, fh, app_mode, t)
        self._draw_toolbar(frame, fw, fh, tool_mode, app_mode, t)
        self._draw_state_line(frame, fw, fh, state, tool_mode, app_mode, gesture, t)
        self._draw_stats_chip(frame, fw, fh, selected_id, num_objects, total_verts, total_faces)

        if app_mode is AppMode.EDIT and tool_mode is ToolMode.BUILD:
            self._draw_build_panel(frame, fw, fh, primitive, t)

        if focus_active:
            self._draw_focus_banner(frame, fw, fh, t)
            self._draw_focus_axis_panel(frame, fw, fh, focus_axis, t)

                                                                          

    def _draw_vignette(self, frame, fw, fh):
        _blend_rect(frame, 0, 0, fw, 38, _DARK_BG, 0.50)
        _blend_rect(frame, 0, fh - self._BAR_H - 8, fw, fh, _DARK_BG, 0.60)

                                                                          

    def _draw_app_mode_badge(self, frame, fw, fh, app_mode, t):
        color = _APP_MODE_COLORS.get(app_mode, _WHITE)
        label = app_mode.name
        pill_w, pill_h = 130, 30
        px = fw - pill_w - 12
        py = 6

        _blend_rect(frame, px, py, px+pill_w, py+pill_h, _DARK_BG, 0.82)
        _blend_rect(frame, px+2, py+2, px+pill_w-2, py+pill_h-2, _GLASS_BG, 0.65)

                         
        cv2.rectangle(frame, (px, py), (px+3, py+pill_h), color, cv2.FILLED)

        _glow_text(frame, label, (px+10, py+pill_h-7), 0.56, color, 2, 2)

        pulse = 0.55 + 0.45 * math.sin(t * 4.0)
        cv2.circle(frame, (px+pill_w-14, py+pill_h//2),
                   5, tuple(int(c*pulse) for c in color), -1)

        _corner_rect(frame, px, py, px+pill_w, py+pill_h, color, 1, 8)

        cv2.putText(frame, "Both\xd74 toggle",
                    (px, py+pill_h+13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.27, _WHITE_DIM, 1, cv2.LINE_AA)

                                                                          

    def _draw_toolbar(self, frame, fw, fh, active, app_mode, t):
        modes = list(ToolMode)
        total_w = self._CELL_W * len(modes) + 8
        xs = (fw - total_w) // 2
        yt = fh - self._BAR_H - 2

        _blend_rect(frame, xs-4, yt-2, xs+total_w+4, fh, _DARK_BG, 0.84)
        _blend_rect(frame, xs, yt, xs+total_w, fh-2, _GLASS_BG, 0.62)
        cv2.line(frame, (xs, yt), (xs+total_w, yt), (55, 65, 88), 1)

        is_edit = (app_mode is AppMode.EDIT)

        for i, mode in enumerate(modes):
            cx = xs + i * self._CELL_W + 4
            is_active = (mode is active) and is_edit
            label_num, label_name = _MODE_LABELS.get(mode, ("?", "?"))
            color = _MODE_COLORS.get(mode, _WHITE)
            cx2 = cx + self._CELL_W - 4

            if is_active:
                pulse = 0.75 + 0.25 * math.sin(t * 5.0)
                _blend_rect(frame, cx, yt, cx2, fh-2,
                            tuple(int(c*0.18) for c in color), 0.88)
                bclr = tuple(int(c*pulse) for c in color)
                cv2.rectangle(frame, (cx, yt), (cx2, yt+3), bclr, cv2.FILLED)
            else:
                dim = tuple(int(c*0.11) for c in color) if is_edit else (12,12,20)
                _blend_rect(frame, cx, yt, cx2, fh-2, dim, 0.5)

            if i > 0:
                cv2.line(frame, (cx, yt+6), (cx, fh-8), (42, 48, 62), 1)

            circ_x = cx + 20
            circ_y = yt + self._BAR_H // 2
            circ_col = color if is_active else (
                tuple(int(c*0.42) for c in color) if is_edit else (38,42,58))

            if is_active:
                cv2.circle(frame, (circ_x, circ_y), 14, circ_col, cv2.FILLED)
                cv2.circle(frame, (circ_x, circ_y), 14,
                           tuple(min(255, int(c*1.3)) for c in circ_col), 1)
                cv2.putText(frame, label_num, (circ_x-5, circ_y+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, _DARK_BG, 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, (circ_x, circ_y), 13, circ_col, 1)
                cv2.putText(frame, label_num, (circ_x-5, circ_y+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, circ_col, 1, cv2.LINE_AA)

            name_col = _WHITE if is_active else circ_col
            cv2.putText(frame, label_name, (cx+38, yt+self._BAR_H//2+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, name_col, 1, cv2.LINE_AA)

        _corner_rect(frame, xs, yt, xs+total_w, fh-2, (55, 75, 110), 1, 10)

                                                                          

    def _draw_state_line(self, frame, fw, fh, state, mode, app_mode, gesture, t):
        x, py = 10, 200
        app_color = _APP_MODE_COLORS.get(app_mode, _WHITE)
        mode_color = _MODE_COLORS.get(mode, _WHITE)

        gest_col = (_GREEN_NEON if gesture is Gesture.PINCH else
                    _ORANGE if gesture is Gesture.FIST else
                    _CYAN if gesture is Gesture.OPEN_PALM else _WHITE_DIM)
        _glow_text(frame, f"GS  {gesture.name}", (x, py), 0.44, gest_col, 1, 1)

        if app_mode is AppMode.VIEW:
            _glow_text(frame, f"VIEW  \xbb  {state.name}", (x, py+22), 0.44, app_color, 1, 1)
        else:
            _glow_text(frame, f"EDIT/{mode.name}  \xbb  {state.name}", (x, py+22), 0.44, mode_color, 1, 1)

                                                                          

    def _draw_stats_chip(self, frame, fw, fh, selected_id, num_objects, tverts, tfaces):
        x, y = 10, 248
        sel = f"#{selected_id}" if selected_id is not None else "\u2014"
        parts = [(f"SEL {sel}", _CYAN),
                 (f"OBJ {num_objects}", _WHITE_DIM),
                 (f"V {tverts}", _WHITE_DIM),
                 (f"F {tfaces}", _WHITE_DIM)]
        ox = x
        for text, col in parts:
            cv2.putText(frame, text, (ox, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0][0]
            ox += tw + 12

                                                                          

    def _draw_focus_banner(self, frame, fw, fh, t):
        pulse = 0.5 + 0.5 * math.sin(t * 6.0)
        label = "\u25c9  FOCUS MODE  |  L-FIST: cycle axis  |  Both TWO: exit"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        tx = (fw - tw) // 2
        ty = 42
        pad = 10

        _blend_rect(frame, tx-pad, ty-th-pad, tx+tw+pad, ty+pad, (8, 16, 36), 0.82)

        ec = tuple(int(c*pulse) for c in _CYAN)
        cv2.rectangle(frame, (tx-pad, ty-th-pad), (tx-pad+3, ty+pad), ec, cv2.FILLED)
        cv2.rectangle(frame, (tx+tw+pad-3, ty-th-pad), (tx+tw+pad, ty+pad), ec, cv2.FILLED)

        bc = tuple(int(c*(0.45+0.45*pulse)) for c in _CYAN)
        cv2.line(frame, (tx-pad, ty-th-pad), (tx+tw+pad, ty-th-pad), bc, 1)
        cv2.line(frame, (tx-pad, ty+pad), (tx+tw+pad, ty+pad), bc, 1)

        _glow_text(frame, label, (tx, ty), 0.50, _CYAN, 2, 2)

                                                                          

    def _draw_focus_axis_panel(self, frame, fw, fh, active_axis, t):
        pulse = 0.5 + 0.5 * math.sin(t * 4.0)
        panel_w = 192
        row_h   = 34
        panel_h = row_h * len(_AXIS_LABELS) + 52
        px = fw - panel_w - 12
        py = fh - self._BAR_H - panel_h - 14

        ac = _AXIS_COLORS.get(active_axis or '', _CYAN)

        _blend_rect(frame, px, py, px+panel_w, py+panel_h, _DARK_BG, 0.90)
        _blend_rect(frame, px+2, py+2, px+panel_w-2, py+panel_h-2, _GLASS_BG, 0.58)
        _scanlines(frame, px, py, px+panel_w, py+panel_h, 0.07)

        bc = tuple(min(255, int(c*(0.60+0.40*pulse))) for c in ac)
        cv2.rectangle(frame, (px, py), (px+panel_w-1, py+panel_h-1), bc, 2)
        cv2.rectangle(frame, (px+3, py+3), (px+panel_w-4, py+panel_h-4),
                      tuple(int(c*0.22) for c in ac), 1)
        _corner_rect(frame, px, py, px+panel_w-1, py+panel_h-1,
                     tuple(min(255, int(c*1.2)) for c in ac), 2, 10)

        cv2.putText(frame, "ROTATION AXIS", (px+10, py+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    tuple(min(255, int(c*0.9)) for c in ac), 1, cv2.LINE_AA)
        cv2.putText(frame, "L\xb7FIST to cycle", (px+10, py+32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, _WHITE_DIM, 1, cv2.LINE_AA)
        cv2.line(frame, (px+6, py+38), (px+panel_w-6, py+38),
                 tuple(int(c*0.38) for c in ac), 1)

        for i, (key, label, angle_deg) in enumerate(_AXIS_LABELS):
            ry = py + 50 + i * row_h
            is_sel = (key == active_axis)
            color = _AXIS_COLORS.get(key, _WHITE_DIM)

            if is_sel:
                rp = 0.55 + 0.45 * pulse
                _blend_rect(frame, px+4, ry-20, px+panel_w-4, ry+12,
                            tuple(int(c*0.22) for c in color), 0.88)
                cv2.rectangle(frame, (px+4, ry-20), (px+panel_w-4, ry+12),
                              tuple(int(c*rp) for c in color), 1)
                cv2.rectangle(frame, (px+4, ry-20), (px+7, ry+12),
                              tuple(int(c*rp) for c in color), cv2.FILLED)
                _glow_text(frame, label, (px+16, ry), 0.42, _WHITE, 1, 2)

                lcx = px+panel_w-24
                lcy = ry-4
                ar = math.radians(angle_deg)
                ll = 13
                dx, dy = int(ll*math.cos(ar)), int(ll*math.sin(ar))
                lc = tuple(min(255, int(c*(0.8+0.2*pulse))) for c in color)
                cv2.line(frame, (lcx-dx, lcy-dy), (lcx+dx, lcy+dy), lc, 2, cv2.LINE_AA)
                cv2.circle(frame, (lcx-dx, lcy-dy), 2, lc, -1)
                cv2.circle(frame, (lcx+dx, lcy+dy), 2, lc, -1)
            else:
                dc = tuple(max(0, int(c*0.36)) for c in color)
                cv2.putText(frame, "  "+label, (px+10, ry),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, dc, 1, cv2.LINE_AA)
                lcx = px+panel_w-24
                lcy = ry-4
                ar = math.radians(angle_deg)
                ll = 10
                dx, dy = int(ll*math.cos(ar)), int(ll*math.sin(ar))
                cv2.line(frame, (lcx-dx, lcy-dy), (lcx+dx, lcy+dy),
                         tuple(max(0, int(c*0.22)) for c in color), 1, cv2.LINE_AA)

                                                                          

    def _draw_build_panel(self, frame, fw, fh, active_prim, t):
        prims = list(PrimitiveType)
        panel_w = 136
        row_h   = 26
        panel_h = row_h * len(prims) + 46
        px = fw - panel_w - 12
        py = fh - self._BAR_H - panel_h - 14

        bc = _MODE_COLORS[ToolMode.BUILD]
        pulse = 0.5 + 0.5 * math.sin(t * 4.5)

        _blend_rect(frame, px, py, px+panel_w, py+panel_h, _DARK_BG, 0.90)
        _blend_rect(frame, px+2, py+2, px+panel_w-2, py+panel_h-2, _GLASS_BG, 0.58)
        _scanlines(frame, px, py, px+panel_w, py+panel_h, 0.07)

        bord = tuple(min(255, int(c*(0.50+0.40*pulse))) for c in bc)
        cv2.rectangle(frame, (px, py), (px+panel_w-1, py+panel_h-1), bord, 2)
        _corner_rect(frame, px, py, px+panel_w-1, py+panel_h-1,
                     tuple(min(255, int(c*1.2)) for c in bc), 2, 10)

        cv2.putText(frame, "PRIMITIVES", (px+10, py+17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, bc, 1, cv2.LINE_AA)
        cv2.putText(frame, "FIST to cycle", (px+10, py+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, _WHITE_DIM, 1, cv2.LINE_AA)
        cv2.line(frame, (px+6, py+36), (px+panel_w-6, py+36),
                 tuple(int(c*0.35) for c in bc), 1)

        for i, prim in enumerate(prims):
            ry = py + 48 + i * row_h
            name = _PRIMITIVE_LABELS.get(prim, "?")
            is_sel = (prim is active_prim)
            if is_sel:
                rp = 0.55 + 0.45 * pulse
                _blend_rect(frame, px+4, ry-18, px+panel_w-4, ry+6,
                            tuple(int(c*0.22) for c in bc), 0.88)
                cv2.rectangle(frame, (px+4, ry-18), (px+7, ry+6),
                              tuple(int(c*rp) for c in bc), cv2.FILLED)
                _glow_text(frame, f"  {name}", (px+14, ry), 0.42, _WHITE, 1, 2)
            else:
                cv2.putText(frame, f"  {name}", (px+14, ry),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                            tuple(int(c*0.34) for c in bc), 1, cv2.LINE_AA)

                                                                          

    @staticmethod
    def draw_gesture_guide(frame: np.ndarray) -> None:
        """Premium gesture reference card."""
        fh, fw = frame.shape[:2]
        card_w = 230
        x = fw - card_w - 8
        y_start = 130

        sections = [
            ("VIEW MODE", _APP_MODE_COLORS[AppMode.VIEW], [
                ("Pinch",           "Grab / move"),
                ("2 fingers",       "Rotate"),
                ("Open palm",       "Release"),
            ]),
            ("MODE SWITCH", _WHITE_DIM, [
                ("Both\xd71",       "Object tool"),
                ("Both\xd72",       "Merge tool"),
                ("Both\xd73",       "Build tool"),
                ("Both\xd74",       "Toggle VIEW/EDIT"),
            ]),
            ("OBJECT MODE", _MODE_COLORS[ToolMode.OBJECT], [
                ("L-Pinch",         "Select / lock"),
                ("R-Move",          "Translate"),
                ("R-Pinch",         "Scale"),
                ("R-Fist",          "Delete"),
                ("R-Two",           "Enter FOCUS"),
                ("L-Thumb Up",      "Clone selected"),
                ("Both Thumb Up",   "Cycle render"),
            ]),
            ("FOCUS MODE", _CYAN, [
                ("L-Fist",          "Cycle axis"),
                ("R-Hand move",     "Rotate on axis"),
                ("Both TWO",        "Exit focus"),
            ]),
            ("MERGE MODE", _MODE_COLORS[ToolMode.MERGE], [
                ("L-Pinch+R-Pinch", "Select pair"),
                ("Hover gallery",   "Preview snap"),
                ("L-Fist",          "Confirm merge"),
            ]),
            ("KEYS", _WHITE_DIM, [
                ("TAB",             "Toggle mode"),
                ("R",               "Cycle render"),
                ("D",               "Duplicate"),
                ("G",               "Guide toggle"),
                ("S",               "Export scene"),
            ]),
        ]

        row_h = 16
        total_h = sum(22 + len(r)*row_h + 6 for _, _, r in sections)

        _blend_rect(frame, x-6, y_start-8, x+card_w+6, y_start+total_h+8, _DARK_BG, 0.90)
        _blend_rect(frame, x-4, y_start-6, x+card_w+4, y_start+total_h+6, _GLASS_BG, 0.58)
        cv2.rectangle(frame, (x-6, y_start-8), (x+card_w+6, y_start+total_h+8), (48,62,88), 1)
        _corner_rect(frame, x-6, y_start-8, x+card_w+6, y_start+total_h+8, _CYAN, 1, 10)

        oy = y_start
        for stitle, scol, rows in sections:
            cv2.putText(frame, f"\u2014 {stitle} \u2014", (x, oy+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, scol, 1, cv2.LINE_AA)
            oy += 20
            for gt, at in rows:
                cv2.putText(frame, gt, (x+4, oy+12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, _WHITE, 1, cv2.LINE_AA)
                cv2.putText(frame, f"\xbb {at}", (x+112, oy+12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, _WHITE_DIM, 1, cv2.LINE_AA)
                oy += row_h
            oy += 6
                                                                          
                                
                                                                          

    _HAND_BONES_BOX = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17),
    ]
    _LM_FINGER = {
        0:0,1:0,2:0,3:0,4:0,
        5:1,6:1,7:1,8:1,
        9:2,10:2,11:2,12:2,
        13:3,14:3,15:3,16:3,
        17:4,18:4,19:4,20:4,
    }
                                                              
                                                       
    _FINGER_BGRs = [
        (255, 200,  80),                            
        (255, 140,  40),                            
        (220,  80, 160),                             
        (180,  50, 220),                           
        (140,  30, 255),                            
    ]
                                                                
    _BOX_BG      = ( 8,  10,  22)                    
    _BOX_SURFACE = (14,  18,  36)                                  

                                
    _L_TINT = (255, 180,  80)                             
    _R_TINT = (255, 120,  40)                            

    def draw_hand_boxes(
        self,
        frame: np.ndarray,
        left_hand,
        right_hand,
        gesture_left: "Gesture" = None,
        gesture_right: "Gesture" = None,
                                                                         
        focus_active: bool = False,
        tool_mode: "ToolMode" = None,
    ) -> None:
        """Draw two fixed skeleton preview boxes above the toolbar.

        Smart positioning: both boxes sit just above the toolbar.
        Left box is always at the left edge.
        Right box moves inward if a focus/build panel is visible on the right.
        """
        fh, fw = frame.shape[:2]
        BOX_W, BOX_H = 165, 148
        PAD = 10
        bar_top = fh - self._BAR_H - 2

                                        
        ly = bar_top - BOX_H - PAD
        ry = ly                       

                             
        lx = PAD

                                                                                      
                                                           
        panel_active = (
            focus_active
            or (tool_mode is not None and tool_mode is ToolMode.BUILD)
        )
        if panel_active:
                                                                                     
            rx = fw - BOX_W - (202 + 12 + PAD + 8)
        else:
            rx = fw - BOX_W - PAD

        self._draw_one_hand_box(frame, lx, ly, BOX_W, BOX_H, left_hand,
                                gesture_left, "L-HAND", self._L_TINT)
        self._draw_one_hand_box(frame, rx, ry, BOX_W, BOX_H, right_hand,
                                gesture_right, "R-HAND", self._R_TINT)

    def _draw_one_hand_box(self, frame, bx, by, bw, bh, hand, gesture, label, tint_color):
        """Render one hand skeleton preview box with royal-blue bones."""
        t = time.perf_counter()
        pulse = 0.55 + 0.45 * math.sin(t * 3.5)

                                      
                                                                      
                                                                                   
                                                       
        
        _blend_rect(frame, bx, by, bx+bw, by+bh, self._BOX_BG, 0.98)
        _blend_rect(frame, bx+3, by+3, bx+bw-3, by+bh-3, self._BOX_SURFACE, 0.90)        
        _scanlines(frame, bx, by, bx+bw, by+bh, 0.03)

                        
        if hand is not None:
            border_pulse = tuple(int(c * (0.50 + 0.45*pulse)) for c in tint_color)
            cv2.rectangle(frame, (bx, by), (bx+bw-1, by+bh-1), border_pulse, 2)
                               
            cv2.rectangle(frame, (bx+3, by+3), (bx+bw-4, by+bh-4),
                          tuple(int(c*0.22) for c in tint_color), 1)
        else:
            cv2.rectangle(frame, (bx, by), (bx+bw-1, by+bh-1), (35, 40, 65), 1)

        _corner_rect(frame, bx, by, bx+bw-1, by+bh-1,
                     tuple(min(255,int(c*1.1)) for c in tint_color) if hand else (32,38,60),
                     2, 10)

                              
        _blend_rect(frame, bx, by, bx+bw, by+18, tint_color, 0.18)
        cv2.line(frame, (bx, by+18), (bx+bw, by+18),
                 tuple(int(c*0.35) for c in tint_color), 1)
                                   
        cv2.rectangle(frame, (bx, by), (bx+3, by+18), tint_color, cv2.FILLED)
        cv2.putText(frame, label, (bx+8, by+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    tuple(min(255,int(c*1.1)) for c in tint_color), 1, cv2.LINE_AA)

                                              
        _blend_rect(frame, bx, by+bh-18, bx+bw, by+bh, self._BOX_BG, 0.92)
        cv2.line(frame, (bx, by+bh-18), (bx+bw, by+bh-18),
                 tuple(int(c*0.28) for c in tint_color), 1)

        if gesture is not None and gesture.name != "NONE":
            gest_col = (_GREEN_NEON if gesture.name == "PINCH" else
                        _ORANGE    if gesture.name == "FIST"  else
                        _CYAN      if gesture.name == "OPEN_PALM" else
                        tuple(min(255,int(c*0.85)) for c in tint_color))
            gname = gesture.name[:10]
            (gtw, _), _ = cv2.getTextSize(gname, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
            gx = bx + (bw - gtw)//2
            _glow_text(frame, gname, (gx, by+bh-5), 0.30, gest_col, 1, 1)
        else:
            cv2.putText(frame, "no hand" if hand is None else "---",
                        (bx + bw//2 - 18, by+bh-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.27, (42, 48, 72), 1, cv2.LINE_AA)

        if hand is None or len(hand) < 21:
            self._draw_ghost_hand(frame, bx, by, bw, bh)
            return

                                                                                 
        lms = hand
        xs = [lm.nx for lm in lms]
        ys = [lm.ny for lm in lms]
        mn_x, mx_x = min(xs), max(xs)
        mn_y, mx_y = min(ys), max(ys)
        rng_x = max(mx_x - mn_x, 0.001)
        rng_y = max(mx_y - mn_y, 0.001)

                                                                  
        inner_x1 = bx + 10
        inner_y1 = by + 22
        inner_x2 = bx + bw - 10
        inner_y2 = by + bh - 22
        usable_w  = inner_x2 - inner_x1
        usable_h  = inner_y2 - inner_y1

        scale = min(usable_w / rng_x, usable_h / rng_y) * 0.82

        cx_lm = (mn_x + mx_x) * 0.5
        cy_lm = (mn_y + mx_y) * 0.5
        center_bx = (inner_x1 + inner_x2) // 2
        center_by = (inner_y1 + inner_y2) // 2

        def lm_to_px(lm):
            px = int(center_bx + (lm.nx - cx_lm) * scale)
            py = int(center_by + (lm.ny - cy_lm) * scale)
            return (max(bx+2, min(bx+bw-2, px)), max(by+2, min(by+bh-2, py)))

        pts = [lm_to_px(lm) for lm in lms]

                                                  
        for a, b in self._HAND_BONES_BOX:
            fa = self._LM_FINGER.get(a, 0)
            fb = self._LM_FINGER.get(b, 0)
            ca = self._FINGER_BGRs[fa]
            cb = self._FINGER_BGRs[fb]
            avg = tuple((ca[i]+cb[i])//2 for i in range(3))
            core  = tuple(min(255, int(v * pulse))        for v in avg)
            glow  = tuple(min(255, int(v * 0.28))         for v in avg)
            mid   = tuple(min(255, int(v * 0.55 * pulse)) for v in avg)
                                         
            cv2.line(frame, pts[a], pts[b], glow, 5, cv2.LINE_AA)
                      
            cv2.line(frame, pts[a], pts[b], mid, 3, cv2.LINE_AA)
                              
            cv2.line(frame, pts[a], pts[b], core, 1, cv2.LINE_AA)

                     
        for i, pt in enumerate(pts):
            fg = self._LM_FINGER.get(i, 0)
            c  = self._FINGER_BGRs[fg]
            cp = tuple(min(255, int(v * pulse)) for v in c)
            glow_j = tuple(int(v * 0.22) for v in c)
                       
            cv2.circle(frame, pt, 6, glow_j, -1, cv2.LINE_AA)
                        
            cv2.circle(frame, pt, 3, cp,     -1, cv2.LINE_AA)
                                              
            if i in (4, 8, 12, 16, 20):
                cv2.circle(frame, pt, 2, (200, 220, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 1, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_ghost_hand(self, frame, bx, by, bw, bh):
        """Dim ghost hand outline when no hand detected."""
        cx = bx + bw//2
        cy = by + 20 + (bh - 38)//2
        dim = (30, 36, 58)
        bright_dim = (48, 55, 85)
        offsets = [(-26,-22),(-10,-36),(4,-38),(18,-32),(28,-18)]
        for i, (ox, oy) in enumerate(offsets):
            cv2.line(frame, (cx, cy+14), (cx+ox, cy+oy), dim, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx+ox, cy+oy), 2, bright_dim, -1)
        cv2.circle(frame, (cx, cy+14), 4, dim, 1)
                                 
        cv2.putText(frame, "- - -", (cx-14, cy+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.26, dim, 1, cv2.LINE_AA)