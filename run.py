"""

Air3D – **SystemManager** architecture  (Phase 7 — VIEW / EDIT mode).


The ``SystemManager`` class owns every subsystem and orchestrates the

per-frame pipeline.  Each logical concern lives in its own method so

the main loop reads as a clear, one-line-per-step schedule.


Pipeline per frame

------------------

1. ``_capture()``       — WebcamStream → BGR frame.

2. ``_detect()``        — MediaPipe hand landmarks (≤ 2 hands).

3. ``_classify()``      — temporally-smoothed gesture per hand.

4. ``_cursor()``        — index-tip → world-space with depth proxy.

5. ``_select()``        — nearest-object lookup.

6. ``_state_machine()`` — App-mode + Tool-mode aware controller.

7. ``_fling()``         — fling-to-delete on GRAB → HOVER transition.

8. ``_transform()``     — apply translation / rotation / two-hand scale.

9. ``_lerp()``          — smooth display positions for all objects.

10. ``_keys()``         — keyboard shortcuts (see below).

11. ``_overlay()``      — 2-D skeleton, HUD, toolbar, profiler, spatial labels.

12. ``_render()``       — OpenGL pass (background + meshes + ghost + cursor).


Application Modes

-----------------

* **VIEW** (default) — navigate the scene.

    - **PINCH** → grab / move object (hand tilt rotates while grabbed).

    - **TWO fingers** → rotate the selected / nearest object via palm orientation.

    - **OPEN_PALM** → release.

* **EDIT** — create and modify geometry.  Mode switching requires

    **both hands** to show the same finger count simultaneously:

    - **Both 1 finger** → OBJECT sub-mode — select, grab, move objects.

    - **Both 2 fingers** → MERGE sub-mode — snap-point merge workflow.

    - **Both 3 fingers** → BUILD sub-mode — spawn primitives (left

      PINCH to place, right FIST to cycle).  Selection & resize disabled.

    - **PINCH** → primary action within current sub-mode.

    - **FIST** (BUILD only) → cycle primitive type.

    - **OPEN_PALM** → release / cancel.


Two-hand interaction (left = select, right = control)

-----------------------------------------------------

Hands are identified by MediaPipe handedness (stable per frame).


* **LEFT hand PINCH** near an object → object is **locked** (selected).

* While locked, **RIGHT hand** controls the object:

  - Move right hand freely      → translate the locked object.

  - **RIGHT PINCH**             → scale (inter-hand distance).

  - **RIGHT FIST**              → delete the locked object.

  - **RIGHT FOUR**              → enter EDIT mode for the object.

* **LEFT hand OPEN_PALM** (or lost) → unlock.

* Right hand alone (unlocked) → cursor moves, **no** accidental grabs.


Toggle VIEW ↔ EDIT with **TAB** or **RIGHT FOUR** while locked.


Keys

----

* **Q** / **Escape** — quit.

* **TAB** — toggle VIEW / EDIT mode.

* **Ctrl+Z** — undo.    **Ctrl+Y** — redo.

* **Shift** (held)  — snap cursor to 0.5-unit grid.

* **V** (held)      — enable vertex-edit mode.

* **S** — export scene (OBJ + STL) into ``exports/``.

* **R** — cycle render mode: SOLID → WIREFRAME → X_RAY → BLUEPRINT.

* **P** — toggle performance graph overlay.

* **G** — toggle gesture reference guide overlay.

* **D** — duplicate selected object.

* **M** — merge selected + nearest objects.

* **1-3** — keyboard shortcut for edit sub-mode switching.

"""


from __future__ import annotations


import time
import math

from datetime import datetime

from typing import Dict, List, Optional, Tuple


import cv2

import glfw

import numpy as np


from src.camera.webcam import WebcamStream

from src.geometry.mesh import Mesh as GPUMesh

from src.geometry.primitives import (

    create_cube,

    create_cylinder,

    create_plane,

    create_pyramid,

    create_sphere,

)

from src.gestures.classifier import Gesture, GestureClassifier

from src.hand_tracking.detector import DetectedHand, HandDetector, HandLandmarks, Landmark, TrackingThread

from dataclasses import dataclass, field as dc_field


from src.interaction.manager import MergeTarget, Scene

from src.interaction.selector import snap_to_grid

from src.interaction.state_machine import Controller, InteractionState

from src.interaction.tools import AppMode, PrimitiveType, ToolManager, ToolMode

from src.interaction.transform_controller import (

    TwoHandScaler,

    apply_rotation,

    apply_pinch_rotation,

    build_model_matrix,

    FocusTransform,

)

from src.interaction.rotation_damper import FocusModeController

from src.renderer.camera_3d import Camera3D

from src.renderer.engine import RenderMode, Renderer

from src.ui.overlay_advanced import AdvancedHUD
from src.renderer.effects import draw_holographic_hand

from src.ui.overlays import ExportNotification, ImportNotification, SpatialOverlay, world_to_screen
from src.ui.import_menu import ImportMenu

from src.utils.exporter import Exporter

from src.utils.importer import Importer, IMPORT_COLOR

from src.utils.profiler import PerformanceMonitor


# ---------------------------------------------------------------------------

# Constants

# ---------------------------------------------------------------------------

_HAND_CONNECTIONS: List[Tuple[int, int]] = [

    (0, 1), (1, 2), (2, 3), (3, 4),

    (0, 5), (5, 6), (6, 7), (7, 8),

    (0, 9), (9, 10), (10, 11), (11, 12),

    (0, 13), (13, 14), (14, 15), (15, 16),

    (0, 17), (17, 18), (18, 19), (19, 20),

    (5, 9), (9, 13), (13, 17),

]


_JOINT_CLR: Tuple[int, int, int] = (0, 255, 128)

_BONE_CLR: Tuple[int, int, int] = (255, 200, 0)

_FPS_CLR: Tuple[int, int, int] = (0, 255, 255)

_STATE_CLR: Tuple[int, int, int] = (255, 255, 255)

_GEO_CLR: Tuple[int, int, int] = (180, 255, 180)


_OBJ_COLOR_HOVER:      Tuple[float, float, float] = (0.95, 0.15, 0.15)
_OBJ_COLOR_HIGHLIGHT:  Tuple[float, float, float] = (1.00, 0.30, 0.20)
_OBJ_COLOR_GRAB:       Tuple[float, float, float] = (0.20, 0.85, 0.35)
_OBJ_COLOR_TRANSFORM:  Tuple[float, float, float] = (0.95, 0.55, 0.15)
_OBJ_COLOR_FOCUS:      Tuple[float, float, float] = (0.6,  0.2,  1.0)
_OBJ_COLOR_SELECTED:   Tuple[float, float, float] = (0.95, 0.15, 0.15)
_OBJ_COLOR_LOCKED:     Tuple[float, float, float] = (1.0,  0.55, 0.05)

_UNMERGE_COMP_COLORS: Tuple = (
    (1.0,  0.22, 0.1),
    (0.15, 0.65, 1.0),
    (0.15, 0.90, 0.35),
    (0.95, 0.85, 0.05),
    (0.75, 0.15, 1.0),
    (0.05, 0.95, 0.85),
)
_UNMERGE_COMP_A_COLOR: Tuple[float, float, float] = _UNMERGE_COMP_COLORS[0]
_UNMERGE_COMP_B_COLOR: Tuple[float, float, float] = _UNMERGE_COMP_COLORS[1]


_CURSOR_NONE: Tuple[float, float, float] = (1.0, 0.35, 0.2)

_CURSOR_PINCH: Tuple[float, float, float] = (1.0, 0.15, 0.15)

_CURSOR_FIST: Tuple[float, float, float] = (1.0, 0.9, 0.1)

_CURSOR_OPEN: Tuple[float, float, float] = (1.0, 1.0, 1.0)

_CURSOR_LOCKED: Tuple[float, float, float] = (0.2, 1.0, 0.6)


_CURSOR_MODE: Dict[ToolMode, Tuple[float, float, float]] = {

    ToolMode.OBJECT:   (1.0, 0.7, 0.25),

    ToolMode.MERGE:    (0.3, 1.0, 0.3),

    ToolMode.BUILD:    (1.0, 0.4, 1.0),

    ToolMode.UNMERGE:  (1.0, 0.3, 0.3),

}


_CURSOR_VIEW: Tuple[float, float, float] = (0.9, 0.85, 0.4)

_CURSOR_ROTATE: Tuple[float, float, float] = (0.3, 0.7, 1.0)

_CURSOR_FOCUS: Tuple[float, float, float] = (0.8, 0.3, 1.0)


_GHOST_COLOR: Tuple[float, float, float] = (0.5, 0.9, 1.0)

_GHOST_ALPHA: float = 0.25


_CURSOR_SCALE_IDLE: float = 1.0

_CURSOR_SCALE_ACTIVE: float = 1.5


_HIGHLIGHT_RADIUS: float = 1.8


_OBJ_LERP: float = 0.15


_CURSOR_SMOOTH: float = 0.40


_PALM_CLOSE_PX: float = 250.0

_PALM_FAR_PX: float = 60.0

_Z_CLOSE: float = 3.0

_Z_FAR: float = -1.0


_FLING_HISTORY_SIZE: int = 5


_DETECT_WIDTH: int = 640

_DETECT_HEIGHT: int = 480


_BG_UPLOAD_SKIP_THRESHOLD_MS: float = 33.0


_VERTEX_PRECISION_SCALE: float = 0.3


_ROTATION_SENSITIVITY: float = 0.35


_FACE_DIRECTIONS: list = [

    np.array([1, 0, 0], dtype=np.float32),

    np.array([-1, 0, 0], dtype=np.float32),

    np.array([0, 1, 0], dtype=np.float32),

    np.array([0, -1, 0], dtype=np.float32),

    np.array([0, 0, 1], dtype=np.float32),

    np.array([0, 0, -1], dtype=np.float32),

]

_FACE_LABELS = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]

_FACE_INDICATOR_COLOR = (0.3, 0.8, 1.0)

_FACE_INDICATOR_ACTIVE = (1.0, 0.4, 0.2)

_FACE_INDICATOR_SCALE = 0.12

_FACE_INDICATOR_ACTIVE_SCALE = 0.22

_MERGE_PARTNER_COLOR = (0.4, 1.0, 0.4)


_GALLERY_MAX_SLOTS = 32

_GALLERY_MARGIN_X = 0.06

_GALLERY_MARGIN_Y = 0.08

_GALLERY_BASE_COLOR = (0.35, 0.55, 0.85)

_GALLERY_PARTNER_COLOR = (0.85, 0.45, 0.35)

_GALLERY_HOVER_COLOR_A = (0.4, 0.7, 1.0)

_GALLERY_HOVER_COLOR_B = (1.0, 0.65, 0.3)

_GALLERY_MANUAL_LABEL = "MANUAL"

_GALLERY_CANCEL_LABEL = "CANCEL"

_GALLERY_CANCEL_COLOR = (0.15, 0.15, 0.85)


@dataclass

class _GallerySlot:

    """One preview cell in the merge-gallery grid."""

    center: np.ndarray

    b_offset: np.ndarray

    label: str

    face_idx: int

    component_idx: int

    is_group: bool = False

    is_manual: bool = False

    is_cancel: bool = False

    screen_cx: float = 0.0

    screen_cy: float = 0.0


def _gallery_grid_layout(n_slots: int) -> Tuple[int, int]:

    """Return (rows, cols) for the merge gallery grid based on slot count."""

    if n_slots <= 4:

        return 2, 2

    elif n_slots <= 8:

        return 2, 4

    elif n_slots <= 16:

        return 4, 4

    else:

        return 4, 8


# ---------------------------------------------------------------------------

# Helpers

# ---------------------------------------------------------------------------

def _lerp3(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:

    """Linear interpolation between two 3-D vectors."""

    return a + t * (b - a)


def _palm_scale_to_z(palm_px: float) -> float:

    t = (palm_px - _PALM_FAR_PX) / (_PALM_CLOSE_PX - _PALM_FAR_PX)

    t = max(0.0, min(1.0, t))

    return _Z_FAR + t * (_Z_CLOSE - _Z_FAR)


def _draw_skeleton(frame: np.ndarray, hand: HandLandmarks) -> None:

    for lm in hand:

        cv2.circle(frame, (lm.px, lm.py), 4, _JOINT_CLR, cv2.FILLED)

    for a, b in _HAND_CONNECTIONS:

        cv2.line(frame, (hand[a].px, hand[a].py),

                 (hand[b].px, hand[b].py), _BONE_CLR, 2)


def _draw_hud(

    frame: np.ndarray,

    fps: float,

    state: InteractionState,

    gesture: Gesture,

    selected_id: Optional[int],

    total_verts: int,

    total_faces: int,

    num_objects: int,

    render_mode: RenderMode = RenderMode.SOLID,

    tool_mode: ToolMode = ToolMode.OBJECT,

    primitive: PrimitiveType = PrimitiveType.CUBE,

    app_mode: AppMode = AppMode.VIEW,

    locked: bool = False,

    gesture_left: Gesture = Gesture.NONE,

    merge_phase: int = 0,

    merge_face: str = "",

    merge_target_info: str = "",

    unmerge_phase: int = 0,

    unmerge_comp_idx: int = 1,

    unmerge_comp_count: int = 0,

) -> None:

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),

                cv2.FONT_HERSHEY_SIMPLEX, 0.75, _FPS_CLR, 2, cv2.LINE_AA)

    state_label = "LOCKED" if locked else state.name

    cv2.putText(frame, f"State: {state_label}", (10, 60),

                cv2.FONT_HERSHEY_SIMPLEX, 0.65, _STATE_CLR, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Right: {gesture.name}", (10, 88),

                cv2.FONT_HERSHEY_SIMPLEX, 0.65, _STATE_CLR, 2, cv2.LINE_AA)

    if locked:

        cv2.putText(frame, f"Left: {gesture_left.name}", (10, 116),

                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2, cv2.LINE_AA)

        y_offset = 144

    else:

        y_offset = 116


    sel_text = str(selected_id) if selected_id is not None else "—"

    cv2.putText(frame, f"Selected: {sel_text}", (10, y_offset),

                cv2.FONT_HERSHEY_SIMPLEX, 0.60, _STATE_CLR, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Objects: {num_objects}  V: {total_verts}  F: {total_faces}",

                (10, y_offset + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, _GEO_CLR, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Render: {render_mode.name}",

                (10, y_offset + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.60, _GEO_CLR, 2, cv2.LINE_AA)


    if merge_phase == 1:

        cv2.putText(frame, "MERGE [1/2]: R-PINCH near partner object",

                    (10, y_offset + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55,

                    (80, 255, 80), 2, cv2.LINE_AA)

    elif merge_phase == 2:

        label = f"MERGE [2/2]: >> {merge_target_info} <<"

        cv2.putText(frame, label,

                    (10, y_offset + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55,

                    (80, 255, 255), 2, cv2.LINE_AA)

    elif merge_phase == 3:

        cv2.putText(frame, "MERGE [MANUAL]: Move cursor, L-FIST to place | OPEN_PALM = back",

                    (10, y_offset + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55,

                    (80, 200, 255), 2, cv2.LINE_AA)

    if unmerge_phase == 1:

        if unmerge_comp_count > 2:

            _comp_label = f"Component {unmerge_comp_idx}/{unmerge_comp_count - 1}"

            cv2.putText(frame,

                        f"SPLIT: {_comp_label} targeted — R-FIST to cycle | R-PINCH to split | L-PALM to cancel",

                        (10, y_offset + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50,

                        (255, 160, 80), 2, cv2.LINE_AA)

        else:

            cv2.putText(frame, "SPLIT: Object selected — R-PINCH to split | L-PALM to cancel",

                        (10, y_offset + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.55,

                        (255, 160, 80), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------

# SystemManager

# ---------------------------------------------------------------------------

class SystemManager:

    """Orchestrates the entire Air3D frame pipeline.


    Subsystems

    ----------

    * ``stream``    — threaded webcam capture.

    * ``detector``  — MediaPipe hand-landmark detector.

    * ``classifier_a / _b`` — per-hand gesture classifiers.

    * ``controller`` — interaction state machine.

    * ``scaler``    — two-hand uniform scaling.

    * ``renderer``  — OpenGL 3.3 window + shaders.

    * ``camera``    — view / projection matrices.

    * ``scene``     — multi-object store + undo/redo.

    * ``profiler``  — per-subsystem timing + live graph.

    * ``spatial``   — billboard info panels (AR overlay).

    """


    def __init__(self) -> None:

        self.stream = WebcamStream()

        self.detector = HandDetector(max_num_hands=2)

        self.tracker = TrackingThread(self.detector)

        self.classifier_a = GestureClassifier()

        self.classifier_b = GestureClassifier()

        self.controller = Controller(grab_radius=_HIGHLIGHT_RADIUS)

        self.scaler = TwoHandScaler()

        self.renderer = Renderer()

        self.camera = Camera3D()

        self.scene = Scene()


        self.profiler = PerformanceMonitor()

        self.spatial = SpatialOverlay()

        self.tool_manager = ToolManager()

        self.advanced_hud = AdvancedHUD()


        self._ghost_meshes: Dict[PrimitiveType, GPUMesh] = {}


        self.frame: Optional[np.ndarray] = None

        self.dt: float = 0.0

        self.fps: float = 0.0

        self.left_hand: Optional[HandLandmarks] = None

        self.right_hand: Optional[HandLandmarks] = None

        self.gesture_left: Gesture = Gesture.NONE

        self.gesture_right: Gesture = Gesture.NONE

        self.cursor_pos: np.ndarray = np.zeros(3, dtype=np.float32)

        self.left_cursor_pos: np.ndarray = np.zeros(3, dtype=np.float32)

        self.active_cursor: np.ndarray = np.zeros(3, dtype=np.float32)

        self.current_state: InteractionState = InteractionState.HOVER

        self.nearest_id: Optional[int] = None

        self.cursor_color: Tuple[float, float, float] = _CURSOR_NONE

        self.cursor_scale: float = _CURSOR_SCALE_IDLE

        self._result: Optional[object] = None


        self._locked: bool = False

        self._locked_obj_id: Optional[int] = None

        self._lock_right_origin: Optional[np.ndarray] = None

        self._lock_obj_origin: Optional[np.ndarray] = None

        self._lock_scale_origin: Optional[float] = None

        self._lock_scale_base: float = 1.0

        self._prev_gesture_right: Gesture = Gesture.NONE


        self._merge_phase: int = 0

        self._merge_partner_id: Optional[int] = None

        self._merge_active_face: int = 0

        self._merge_targets: List[MergeTarget] = []

        self._merge_target_idx: int = 0

        self._merge_manual_cursor_pos: Optional[np.ndarray] = None

        self._merge_phase3_entry_time: float = 0.0

        self._merge_hover_start: float = 0.0

        self._merge_prev_hover_idx: int = -1

        self._merge_gallery: List[_GallerySlot] = []

        self._merge_gallery_idx: int = 0

        self._gallery_preview_scale: float = 0.55

        self._merge_grid_rows: int = 0

        self._merge_grid_cols: int = 0


        self._cursor_history: List[Tuple[float, np.ndarray]] = []

        self._prev_state: InteractionState = InteractionState.HOVER

        self._prev_gesture_left: Gesture = Gesture.NONE


        self._split_feedback_time: float = 0.0
        self._unmerge_phase: int = 0
        self._unmerge_comp_idx: int = 1
        self._unmerge_comp_count: int = 0
        self._merge_release_cooldown: float = 0.0

        self._merge_feedback_time: float = 0.0
        self._merge_feedback_id: int = -1
        self._MERGE_FEEDBACK_DURATION: float = 2.0

        self._clone_feedback_time: float = 0.0
        self._clone_feedback_id: int = -1
        self._CLONE_FEEDBACK_DURATION: float = 1.5

        self._split_feedback_ids: Tuple[int, int] = (-1, -1)

        self._SPLIT_FEEDBACK_DURATION: float = 2.0


        self._prev_s: bool = False

        self._prev_r: bool = False

        self._prev_p: bool = False

        self._prev_g: bool = False

        self._prev_d: bool = False

        self._prev_m: bool = False

        self._prev_u: bool = False

        self._prev_tab: bool = False

        self._prev_thumb_up_right: Gesture = Gesture.NONE
        self._prev_thumb_up_left: Gesture = Gesture.NONE

        self._export_notif: ExportNotification = ExportNotification()
        self._prev_hangloose_right: bool = False
        self._last_export_time: float = 0.0

        self._import_notif: ImportNotification = ImportNotification()
        self._prev_i: bool = False
        self._imported_paths: set = set()

        # ---------------------------------------------------------------
        # Import menu  (NEW: gesture = Left TWO + Right THREE, Object Mode)
        # Scroll : Right FIST (rising edge) — handled in _state_machine()
        # Select : Left PINCH (rising edge) — handled in _state_machine()
        # ---------------------------------------------------------------
        self._import_menu: ImportMenu = ImportMenu(imports_folder="assets/imports")
        # Edge-detection flags for the toggle combo
        self._prev_two_left: bool = False
        self._prev_three_right: bool = False           # ← fixed name (was "hangloose")

        self._banner_frame: np.ndarray | None = None
        self._banner_frame_bgra: np.ndarray | None = None
        # Pre-allocated BGRA and alpha buffers for banner compositing
        self._banner_bgra_buf: np.ndarray | None = None
        self._banner_alpha_buf: np.ndarray | None = None

        self.show_gesture_guide: bool = False


        self._focus_active: bool = False

        self._focus_obj_id: Optional[int] = None

        self._focus_saved_pos: Optional[np.ndarray] = None

        self._focus_controller: FocusModeController = FocusModeController()

        self._focus_transform: FocusTransform = FocusTransform()

        self._focus_axis: str = 'horizontal'

        self._prev_tool_mode: ToolMode = ToolMode.OBJECT


        self.show_profiler: bool = True

        self._frame_counter: int = 0  # overlay throttle counter


        self.view: np.ndarray = np.zeros((4, 4), dtype=np.float32)

        self.proj: np.ndarray = np.zeros((4, 4), dtype=np.float32)


        self._prev_time: float = 0.0


        self._cursor_mesh: Optional[GPUMesh] = None


        self._running: bool = False

        # Pre-allocated buffer for detection resize (avoids per-frame allocation)
        self._detect_buf: np.ndarray = np.empty(
            (_DETECT_HEIGHT, _DETECT_WIDTH, 3), dtype=np.uint8
        )


    # -----------------------------------------------------------------------

    def start(self) -> None:

        """Initialise all subsystems and populate the default scene."""

        self.stream.start()

        print(

            f"[Air3D] Webcam — {self.stream._width}x{self.stream._height}, "

            f"AR {self.stream.get_frame_aspect_ratio():.4f}"

        )

        self.renderer.start()

        self.tracker.start()


        self._cursor_mesh = create_sphere(radius=0.10, segments=16)

        self._cursor_mesh.compute_normals()

        self._cursor_mesh.upload()


        cube1 = create_cube(side_length=1.0)

        cube1.compute_normals(); cube1.upload()

        self.scene.add_object(cube1, position=np.array([0.0, 0.0, 0.0]),

                              color=_OBJ_COLOR_HOVER)


        cube2 = create_cube(side_length=0.7)

        cube2.compute_normals(); cube2.upload()

        self.scene.add_object(cube2, position=np.array([2.5, 0.0, 0.0]),

                              color=(0.85, 0.45, 0.35))


        sphere1 = create_sphere(radius=0.5, segments=20, rings=14)

        sphere1.compute_normals(); sphere1.upload()

        self.scene.add_object(sphere1, position=np.array([-2.5, 0.0, 0.0]),

                              color=(0.45, 0.80, 0.55))


        self._ghost_meshes = self._create_ghost_meshes()

        self._load_imports_folder(silent=True)

        self._load_startup_files()


        self.view = self.camera.get_view_matrix()

        self.proj = self.camera.get_projection_matrix()


        self._prev_time = time.perf_counter()

        self._running = True


    def shutdown(self) -> None:

        """Release every subsystem cleanly."""

        self.tracker.stop()

        if self._cursor_mesh is not None:

            self._cursor_mesh.release()

        for gm in self._ghost_meshes.values():

            gm.release()

        for obj in self.scene.objects:

            obj.mesh.release()

        self.detector.close()

        self.stream.stop()

        self.renderer.shutdown()

        print("[Air3D] Shut down cleanly.")


    # -----------------------------------------------------------------------

    # Helpers

    # -----------------------------------------------------------------------

    @staticmethod

    def _get_nearest_face(cursor: np.ndarray, obj_pos: np.ndarray) -> int:

        delta = cursor - obj_pos

        abs_delta = np.abs(delta)

        axis = int(np.argmax(abs_delta))

        sign = 1 if delta[axis] >= 0 else -1

        return axis * 2 + (0 if sign > 0 else 1)


    def _exit_focus_mode(self) -> None:

        """Cleanly exit focus mode, restoring object position and scale."""

        if not self._focus_active:

            return

        fo = self.scene.get(self._focus_obj_id)

        if fo is not None:

            last_matrix = getattr(fo, '_focus_matrix', fo.model_matrix)

            restored = self._focus_transform.exit(last_matrix)

            fo.position = restored[0:3, 3].copy()

            fo.display_position = fo.position.copy()

            saved_scale = self._focus_transform.pre_focus_scale

            if saved_scale > 1e-8:

                fo.scale = saved_scale

            rot = fo.rotation.copy()

            for col in range(3):

                col_vec = rot[0:3, col]

                length = float(np.linalg.norm(col_vec))

                if length > 1e-8:

                    rot[0:3, col] = col_vec / length

            fo.rotation = rot

            if hasattr(fo, '_focus_matrix'):

                del fo._focus_matrix

        self._focus_active = False

        self._focus_obj_id = None

        self._focus_controller.exit()

        print("[Air3D] FOCUS MODE exited")


    def _reset_merge(self) -> None:

        """Clear all merge-mode state."""

        self._merge_phase = 0

        self._merge_partner_id = None

        self._merge_active_face = 0

        self._merge_targets = []

        self._merge_target_idx = 0

        self._merge_manual_cursor_pos = None

        self._merge_phase3_entry_time = 0.0

        self._merge_hover_start = 0.0

        self._merge_prev_hover_idx = -1

        self._merge_gallery = []

        self._merge_gallery_idx = 0

        self._gallery_preview_scale = 0.55

        self._merge_grid_rows = 0

        self._merge_grid_cols = 0


    # -----------------------------------------------------------------------

    def _build_merge_gallery(

        self,

        base_obj,

        partner_obj,

        targets: List[MergeTarget],

        fw: int = 640,

        fh: int = 480,

    ) -> List[_GallerySlot]:

        import math as _math

        verts_a = base_obj.mesh.vertices

        verts_b = partner_obj.mesh.vertices

        snap_slots: List[_GallerySlot] = []

        for tgt in targets:

            if tgt.is_manual:

                continue

            fi = tgt.face_idx

            if tgt.is_group or tgt.component_idx < 0:

                ref = verts_a

            else:

                comp = base_obj.merge_components[tgt.component_idx]

                ref = verts_a[comp.vert_start:comp.vert_end]

            a_min, a_max = ref.min(axis=0), ref.max(axis=0)

            vb = verts_b.copy()

            b_min, b_max = vb.min(axis=0), vb.max(axis=0)

            ax = fi // 2

            sign = 1.0 if (fi % 2 == 0) else -1.0

            if tgt.is_group and len(base_obj.merge_components) > 1:

                g_size = a_max - a_min

                b_size = b_max - b_min

                b_cen = (b_min + b_max) / 2.0

                for a2 in range(3):

                    if a2 != ax and b_size[a2] > 1e-6:

                        sf = g_size[a2] / b_size[a2]

                        vb[:, a2] = b_cen[a2] + (vb[:, a2] - b_cen[a2]) * sf

                b_min, b_max = vb.min(axis=0), vb.max(axis=0)

            a_cen = (a_min + a_max) / 2.0

            b_cen = (b_min + b_max) / 2.0

            offset = np.zeros(3, dtype=np.float32)

            if sign > 0:

                offset[ax] = a_max[ax] - b_min[ax]

            else:

                offset[ax] = a_min[ax] - b_max[ax]

            for a2 in range(3):

                if a2 != ax:

                    offset[a2] = a_cen[a2] - b_cen[a2]

            if tgt.is_group:

                label = f"G:{_FACE_LABELS[fi]}"

            else:

                n_comp = len(base_obj.merge_components)

                if n_comp > 1:

                    label = f"C{tgt.component_idx}:{_FACE_LABELS[fi]}"

                else:

                    label = _FACE_LABELS[fi]

            snap_slots.append(_GallerySlot(

                center=np.zeros(3, dtype=np.float32),

                b_offset=offset.astype(np.float32),

                label=label,

                face_idx=fi,

                component_idx=tgt.component_idx,

                is_group=tgt.is_group,

            ))

        max_snaps = _GALLERY_MAX_SLOTS - 2

        if len(snap_slots) > max_snaps:

            snap_slots = snap_slots[:max_snaps]

        slots: List[_GallerySlot] = list(snap_slots)

        slots.append(_GallerySlot(

            center=np.zeros(3, dtype=np.float32),

            b_offset=np.array([0.0, 1.2, 0.0], dtype=np.float32),

            label=_GALLERY_MANUAL_LABEL,

            face_idx=-1,

            component_idx=-1,

            is_manual=True,

        ))

        slots.append(_GallerySlot(

            center=np.zeros(3, dtype=np.float32),

            b_offset=np.zeros(3, dtype=np.float32),

            label=_GALLERY_CANCEL_LABEL,

            face_idx=-1,

            component_idx=-1,

            is_cancel=True,

        ))

        n = len(slots)

        rows, cols = _gallery_grid_layout(n)

        self._merge_grid_rows = rows

        self._merge_grid_cols = cols

        margin_x = fw * _GALLERY_MARGIN_X

        margin_y = fh * _GALLERY_MARGIN_Y

        usable_w = fw - 2 * margin_x

        usable_h = fh - 2 * margin_y

        cell_w_px = usable_w / cols

        cell_h_px = usable_h / rows

        cam_dist = 5.0

        fov_rad = _math.radians(45.0)

        half_h = cam_dist * _math.tan(fov_rad / 2.0)

        half_w = half_h * (fw / fh)

        cell_w_world = (cell_w_px / fw) * 2.0 * half_w

        cell_h_world = (cell_h_px / fh) * 2.0 * half_h

        cell_world_min = min(cell_w_world, cell_h_world)

        a_bbox = verts_a.max(axis=0) - verts_a.min(axis=0)

        b_bbox = verts_b.max(axis=0) - verts_b.min(axis=0)

        a_extent = float(np.max(a_bbox))

        b_extent = float(np.max(b_bbox))

        max_single_extent = max(a_extent, b_extent, 0.1)

        max_combined_extent = max_single_extent

        for _slot in snap_slots:

            combined = max_single_extent + float(np.max(np.abs(_slot.b_offset)))

            if combined > max_combined_extent:

                max_combined_extent = combined

        fitting_scale = (cell_world_min * 0.38) / max_combined_extent

        preview_scale = max(0.15, min(cell_world_min * 0.28, fitting_scale))

        self._gallery_preview_scale = preview_scale

        for i, slot in enumerate(slots):

            row = i // cols

            col = i % cols

            sx = margin_x + cell_w_px * (col + 0.5)

            sy = margin_y + cell_h_px * (row + 0.5)

            slot.screen_cx = sx

            slot.screen_cy = sy

            ndc_x = (sx / fw) * 2.0 - 1.0

            ndc_y = 1.0 - (sy / fh) * 2.0

            slot.center = np.array([

                ndc_x * half_w,

                ndc_y * half_h,

                0.0,

            ], dtype=np.float32)

        return slots


    @staticmethod

    def _create_ghost_meshes() -> Dict[PrimitiveType, GPUMesh]:

        factories = {

            PrimitiveType.CUBE:     lambda: create_cube(side_length=0.6),

            PrimitiveType.SPHERE:   lambda: create_sphere(radius=0.35, segments=14, rings=10),

            PrimitiveType.CYLINDER: lambda: create_cylinder(radius=0.3, height=0.6, segments=16),

            PrimitiveType.PYRAMID:  lambda: create_pyramid(base_size=0.6, height=0.6),

            PrimitiveType.PLANE:    lambda: create_plane(width=0.8, depth=0.8, subdivisions=1),

        }

        ghosts: Dict[PrimitiveType, GPUMesh] = {}

        for ptype, factory in factories.items():

            mesh = factory()

            mesh.compute_normals()

            mesh.upload()

            ghosts[ptype] = mesh

        return ghosts


    def _spawn_primitive(self, ptype: PrimitiveType) -> None:

        factories = {

            PrimitiveType.CUBE:     lambda: create_cube(side_length=1.0),

            PrimitiveType.SPHERE:   lambda: create_sphere(radius=0.5, segments=20, rings=14),

            PrimitiveType.CYLINDER: lambda: create_cylinder(radius=0.4, height=1.0, segments=20),

            PrimitiveType.PYRAMID:  lambda: create_pyramid(base_size=1.0, height=1.0),

            PrimitiveType.PLANE:    lambda: create_plane(width=1.5, depth=1.5, subdivisions=2),

        }

        factory = factories.get(ptype)

        if factory is None:

            return

        mesh = factory()

        mesh.compute_normals()

        mesh.upload()

        new_id = self.scene.add_object(

            mesh, position=self.active_cursor.copy(),

            color=_OBJ_COLOR_HOVER,

        )

        print(f"[Air3D] Spawned {ptype.name} at {self.active_cursor} → id {new_id}")


    # -----------------------------------------------------------------------
    # Pipeline steps
    # -----------------------------------------------------------------------

    def _capture(self) -> bool:

        self.profiler.begin_webcam()

        grabbed, self.frame = self.stream.read()

        self.profiler.end_webcam()

        if not grabbed:

            return False

        self.frame = cv2.flip(self.frame, 1)  # selfie mirror (must not be in-place)

        now = time.perf_counter()

        self.dt = now - self._prev_time

        self._prev_time = now

        self.fps = 1.0 / self.dt if self.dt > 0 else 0.0

        self.profiler.tick(self.dt)

        return True


    def _detect(self) -> None:

        self.profiler.begin_inference()

        h, w = self.frame.shape[:2]

        if w > _DETECT_WIDTH or h > _DETECT_HEIGHT:

            cv2.resize(

                self.frame, (_DETECT_WIDTH, _DETECT_HEIGHT),

                dst=self._detect_buf,

                interpolation=cv2.INTER_LINEAR,

            )

            detect_frame = self._detect_buf

        else:

            detect_frame = self.frame

        self.tracker.submit_frame(detect_frame)

        all_hands: List[DetectedHand] = self.tracker.get_latest_landmarks()

        self.profiler.end_inference()

        self.left_hand = None

        self.right_hand = None

        for dh in all_hands:

            if dh.label == "Left" and self.left_hand is None:

                self.left_hand = dh.landmarks

            elif dh.label == "Right" and self.right_hand is None:

                self.right_hand = dh.landmarks


    def _classify(self) -> None:
        """Classify gestures for each detected hand and handle import menu toggle.

        Import menu toggle gesture: Left TWO + Right THREE (rising edge).
        Menu is only accessible in OBJECT tool mode (any app mode).
        Scrolling and selection are handled in _state_machine() so that
        rising-edge tracking is consolidated in one place.
        """

        self.gesture_left = (

            self.classifier_a.classify(self.left_hand) if self.left_hand else Gesture.NONE

        )

        self.gesture_right = (

            self.classifier_b.classify(self.right_hand) if self.right_hand else Gesture.NONE

        )

        if self.left_hand is None:

            self.classifier_a.reset()

        if self.right_hand is None:

            self.classifier_b.reset()

        # ------------------------------------------------------------------
        # Import menu toggle: Left TWO + Right THREE, OBJECT mode only.
        # Scroll / select logic lives entirely in _state_machine() so that
        # _prev_gesture_* is committed in exactly one place.
        # ------------------------------------------------------------------
        is_object_mode = (self.tool_manager.mode is ToolMode.OBJECT)

        two_left    = self.gesture_left  is Gesture.TWO
        three_right = self.gesture_right is Gesture.THREE

        if (
            is_object_mode
            and two_left and three_right
            and not (self._prev_two_left and self._prev_three_right)
        ):
            self._import_menu.toggle()
            print("[Air3D] Import menu", "opened" if self._import_menu._visible else "closed")

        elif not is_object_mode and self._import_menu._visible:
            # Auto-close if the user leaves OBJECT mode
            self._import_menu.close()
            print("[Air3D] Import menu closed (mode changed)")

        self._prev_two_left    = two_left
        self._prev_three_right = three_right


    def _cursor(self) -> None:
        """Compute 3-D cursor position from the right hand.

        Skipped while the import menu is visible so the cursor doesn't
        accidentally trigger scene interactions.
        """

        if self._import_menu._visible:
            return

        if self.right_hand is not None:

            tip: Landmark = self.right_hand[8]

            wrist: Landmark = self.right_hand[0]

            idx_mcp: Landmark = self.right_hand[5]

            target = np.array([

                tip.gl_x * 3.0,

                tip.gl_y * 2.5,

                _palm_scale_to_z(

                    HandDetector.get_distance(wrist, idx_mcp, use_pixel=True)

                ),

            ], dtype=np.float32)

            if self.current_state is InteractionState.VERTEX_EDIT:

                delta = target - self.cursor_pos

                target = self.cursor_pos + delta * _VERTEX_PRECISION_SCALE

            self.cursor_pos = _lerp3(self.cursor_pos, target, 1.0 - _CURSOR_SMOOTH)

        shift_held: bool = (

            self.renderer._window is not None

            and glfw.get_key(self.renderer._window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS

        )

        self.active_cursor = (

            snap_to_grid(self.cursor_pos) if shift_held else self.cursor_pos

        )

        now = time.perf_counter()

        self._cursor_history.append((now, self.active_cursor.copy()))

        # Compute left-hand cursor position (used for left-pinch selection proximity)
        if self.left_hand is not None:
            tip_l = self.left_hand[8]
            wrist_l = self.left_hand[0]
            idx_mcp_l = self.left_hand[5]
            self.left_cursor_pos = np.array([
                tip_l.gl_x * 3.0,
                tip_l.gl_y * 2.5,
                _palm_scale_to_z(
                    HandDetector.get_distance(wrist_l, idx_mcp_l, use_pixel=True)
                ),
            ], dtype=np.float32)

        if len(self._cursor_history) > _FLING_HISTORY_SIZE:

            self._cursor_history.pop(0)


    def _select(self) -> None:
        """Find the nearest scene object to the cursor.

        Skipped while the import menu is visible or in BUILD mode.
        """

        if self._import_menu._visible:
            self.nearest_id = None
            return

        in_build = (

            self.tool_manager.app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.BUILD

        )

        if in_build:

            self.nearest_id = None

            return

        # Hover highlight tracks the RIGHT hand cursor (active_cursor).
        # The LEFT hand cursor is only used at the moment of left PINCH.
        self.nearest_id = self.scene.find_nearest_object(

            self.active_cursor, max_distance=_HIGHLIGHT_RADIUS,

        )


    def _state_machine(self) -> None:
        """Advance the interaction state machine.

        When the import menu is visible, ONLY menu gestures are processed
        (Right FIST = scroll down, Left PINCH = confirm selection).
        All other scene interactions are suspended until the menu closes.
        """

        # ------------------------------------------------------------------
        # IMPORT MENU modal — process menu gestures only, then return.
        # ------------------------------------------------------------------
        if self._import_menu._visible:
            files = getattr(self._import_menu, '_files', [])
            n_files = len(files)

            if n_files > 0:
                # Right FIST (rising edge) → scroll selected index down by one
                if (
                    self.gesture_right is Gesture.FIST
                    and self._prev_gesture_right is not Gesture.FIST
                ):
                    new_idx = (self._import_menu._selected_index + 1) % n_files
                    self._import_menu._selected_index = new_idx
                    # Keep scroll offset so selected item is always visible
                    self._import_menu._scroll_offset = float(
                        max(0, new_idx - 5)
                    )

                # Left PINCH (rising edge) → import the highlighted file
                if (
                    self.gesture_left is Gesture.PINCH
                    and self._prev_gesture_left is not Gesture.PINCH
                ):
                    idx = self._import_menu._selected_index
                    if 0 <= idx < n_files:
                        selected_file = files[idx]
                        self._import_menu.close()
                        import_path = self._import_menu._imports_folder / selected_file.name
                        mesh = Importer.load_obj(import_path)
                        if mesh is not None:
                            pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                            self.scene.add_object(mesh, position=pos, color=IMPORT_COLOR)
                            self._import_notif.trigger(
                                selected_file.name, count=1, use_electric_cyan=True
                            )
                            print(f"[Air3D] Imported '{selected_file.name}' from import menu")

            # Commit prev-gesture so next frame gets clean edge signals.
            self._prev_gesture_left  = self.gesture_left
            self._prev_gesture_right = self.gesture_right
            return

        # ------------------------------------------------------------------
        # Normal scene interaction below
        # ------------------------------------------------------------------

        app_mode = self.tool_manager.app_mode

        in_merge = (

            app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.MERGE

        )

        in_unmerge = (

            app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.UNMERGE

        )

        in_build = (

            app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.BUILD

        )

        _merge_cooldown_active = (
            time.perf_counter() - self._merge_release_cooldown < 0.6
        )

        # ------------------------------------------------------------------
        # LEFT PINCH near object → lock it
        # ------------------------------------------------------------------
        if (

            not self._locked

            and not in_build

            and not _merge_cooldown_active

            and self.gesture_left is Gesture.PINCH

            and self._prev_gesture_left is not Gesture.PINCH

            and self.nearest_id is not None

        ):

            obj = self.scene.get(self.nearest_id)

            if obj is not None:

                # nearest_id set by RIGHT hand hover means object is
                # already highlighted. Left pinch confirms selection;
                # no left-hand proximity check needed.
                self._locked = True

                self._locked_obj_id = self.nearest_id

                self.scene.selected_id = self.nearest_id

                self._lock_obj_origin = obj.position.copy()

                self._lock_right_origin = None

                self._lock_scale_origin = None

                self._lock_scale_base = obj.scale

                self.current_state = InteractionState.GRAB

                if in_merge:

                    self._merge_phase = 1

                elif in_unmerge:

                    self._unmerge_phase = 1

                    _locked_obj_ref = self.scene.get(self.nearest_id)

                    self._unmerge_comp_count = (

                        len(_locked_obj_ref.merge_components)

                        if _locked_obj_ref else 0

                    )

                    self._unmerge_comp_idx = max(1, self._unmerge_comp_count - 1)

                    print(

                        f"[Air3D] UNMERGE phase 1: object {self.nearest_id} selected "

                        f"({self._unmerge_comp_count} components) — "

                        f"R-FIST to cycle, R-PINCH to split"

                    )

                print(f"[Air3D] LOCKED object {self.nearest_id} (left PINCH)")


        # ------------------------------------------------------------------
        # LEFT OPEN_PALM / hand lost → unlock
        # ------------------------------------------------------------------
        if self._locked and self._merge_phase not in (2, 3) and not self._focus_active:

            left_releases = (

                self.gesture_left is Gesture.OPEN_PALM

                or self.left_hand is None

            )

            locked_obj = (

                self.scene.get(self._locked_obj_id)

                if self._locked_obj_id is not None else None

            )

            if left_releases or locked_obj is None:

                if locked_obj is not None:

                    print(f"[Air3D] UNLOCKED object {self._locked_obj_id}")

                self._exit_focus_mode()

                self._locked = False

                self._locked_obj_id = None

                self._lock_right_origin = None

                self._lock_obj_origin = None

                self._lock_scale_origin = None

                self._reset_merge()

                self.scene.selected_id = None

                self.current_state = InteractionState.HOVER


        # ------------------------------------------------------------------
        # Locked object interactions
        # ------------------------------------------------------------------
        if self._locked and self._locked_obj_id is not None:

            locked_obj = self.scene.get(self._locked_obj_id)

            if locked_obj is not None:

                self.scene.selected_id = self._locked_obj_id

                self.current_state = InteractionState.GRAB

                if self.right_hand is not None and self._lock_right_origin is None:

                    self._lock_right_origin = self.active_cursor.copy()

                    self._lock_obj_origin = locked_obj.position.copy()


                # --------------------------------------------------------------
                # MERGE mode
                # --------------------------------------------------------------
                if in_merge and self._merge_phase >= 1:

                    if self._merge_phase == 1:

                        if (

                            self.gesture_right is Gesture.PINCH

                            and self._prev_gesture_right is not Gesture.PINCH

                        ):

                            partner_id: Optional[int] = None

                            best_dist = _HIGHLIGHT_RADIUS

                            for obj in self.scene.objects:

                                if obj.id == self._locked_obj_id:

                                    continue

                                d = float(np.linalg.norm(

                                    self.active_cursor - obj.display_position

                                ))

                                if d < best_dist:

                                    best_dist = d

                                    partner_id = obj.id

                            if partner_id is not None:

                                self._merge_partner_id = partner_id

                                self._merge_phase = 2

                                self._merge_targets = self.scene.get_merge_targets(

                                    self._locked_obj_id

                                )

                                self._merge_targets.append(MergeTarget(

                                    component_idx=-1,

                                    face_idx=0,

                                    position=np.zeros(3, dtype=np.float32),

                                    is_group=False,

                                    is_manual=True,

                                ))

                                self._merge_target_idx = 0

                                self._merge_manual_cursor_pos = None

                                base = self.scene.get(self._locked_obj_id)

                                partner = self.scene.get(partner_id)

                                if base is not None and partner is not None:

                                    _fw_g = self.frame.shape[1] if self.frame is not None else 640

                                    _fh_g = self.frame.shape[0] if self.frame is not None else 480

                                    self._merge_gallery = self._build_merge_gallery(

                                        base, partner, self._merge_targets,

                                        _fw_g, _fh_g,

                                    )

                                self._merge_gallery_idx = 0

                                self._merge_hover_start = time.perf_counter()

                                self._merge_prev_hover_idx = -1

                                print(

                                    f"[Air3D] MERGE GALLERY: partner {partner_id}, "

                                    f"{len(self._merge_gallery)} slots"

                                )


                    elif self._merge_phase == 2:

                        if self._merge_gallery:

                            cursor_2d: Optional[np.ndarray] = None

                            if self.right_hand is not None:

                                tip = self.right_hand[8]

                                if self.frame is not None:

                                    _fh_c, _fw_c = self.frame.shape[:2]

                                    cursor_2d = np.array(

                                        [tip.nx * _fw_c, tip.ny * _fh_c],

                                        dtype=np.float32,

                                    )

                            best_gi = self._merge_gallery_idx

                            if (cursor_2d is not None

                                    and self.frame is not None

                                    and self._merge_grid_cols > 0

                                    and self._merge_grid_rows > 0):

                                fh, fw = self.frame.shape[:2]

                                mg_x = fw * _GALLERY_MARGIN_X

                                mg_y = fh * _GALLERY_MARGIN_Y

                                u_w = fw - 2 * mg_x

                                u_h = fh - 2 * mg_y

                                c_w = u_w / self._merge_grid_cols

                                c_h = u_h / self._merge_grid_rows

                                gc = int((cursor_2d[0] - mg_x) / c_w)

                                gr = int((cursor_2d[1] - mg_y) / c_h)

                                gc = max(0, min(gc, self._merge_grid_cols - 1))

                                gr = max(0, min(gr, self._merge_grid_rows - 1))

                                idx = gr * self._merge_grid_cols + gc

                                if idx < len(self._merge_gallery):

                                    best_gi = idx

                                else:

                                    best_gi = len(self._merge_gallery) - 1

                            self._merge_gallery_idx = best_gi

                            slot = self._merge_gallery[best_gi]

                            if not slot.is_manual:

                                self._merge_active_face = slot.face_idx

                            if best_gi != self._merge_prev_hover_idx:

                                self._merge_hover_start = time.perf_counter()

                                self._merge_prev_hover_idx = best_gi

                        if (

                            self.gesture_left is Gesture.FIST

                            and self._prev_gesture_left is not Gesture.FIST

                            and self._merge_gallery

                        ):

                            slot = self._merge_gallery[self._merge_gallery_idx]

                            if slot.is_cancel:

                                print("[Air3D] MERGE CANCELLED (gallery)")

                                self._locked = False

                                self._locked_obj_id = None

                                self._lock_right_origin = None

                                self._lock_obj_origin = None

                                self._lock_scale_origin = None

                                self._reset_merge()

                                self.scene.selected_id = None

                                self.current_state = InteractionState.HOVER

                                self._prev_state = InteractionState.HOVER

                                self._cursor_history.clear()

                            elif slot.is_manual:

                                self._merge_phase = 3

                                self._merge_manual_cursor_pos = self.active_cursor.copy()

                                self._merge_phase3_entry_time = time.perf_counter()

                                print("[Air3D] MERGE MANUAL — move cursor to position, L-FIST to confirm")

                            else:

                                new_id: Optional[int] = None

                                new_id = self.scene.merge_objects_at_face(

                                    self._locked_obj_id,

                                    self._merge_partner_id,

                                    slot.face_idx,

                                    target_component=slot.component_idx,

                                    b_offset=slot.b_offset,

                                )

                                kind = "GROUP" if slot.is_group else f"comp#{slot.component_idx}"

                                if new_id is not None:

                                    print(

                                        f"[Air3D] MERGED "

                                        f"{self._locked_obj_id}+{self._merge_partner_id} "

                                        f"on {kind} face {slot.label} → {new_id}"

                                    )

                                    self._merge_feedback_time = time.perf_counter()

                                    self._merge_feedback_id = new_id

                                self._locked = False

                                self._locked_obj_id = None

                                self._lock_right_origin = None

                                self._lock_obj_origin = None

                                self._lock_scale_origin = None

                                self._reset_merge()

                                self.scene.selected_id = None

                                self.current_state = InteractionState.HOVER

                                self._prev_state = InteractionState.HOVER

                                self._cursor_history.clear()

                                self._merge_release_cooldown = time.perf_counter()


                    elif self._merge_phase == 3:

                        self._merge_manual_cursor_pos = self.active_cursor.copy()

                        _phase3_cooldown = 0.4

                        _phase3_elapsed = time.perf_counter() - self._merge_phase3_entry_time

                        if (

                            self.gesture_left is Gesture.FIST

                            and self._prev_gesture_left is not Gesture.FIST

                            and _phase3_elapsed > _phase3_cooldown

                        ):

                            new_id = self.scene.merge_objects_at_position(

                                self._locked_obj_id,

                                self._merge_partner_id,

                                self._merge_manual_cursor_pos,

                            )

                            if new_id is not None:

                                print(

                                    f"[Air3D] MERGED "

                                    f"{self._locked_obj_id}+{self._merge_partner_id} "

                                    f"MANUAL → {new_id}"

                                )

                                self._merge_feedback_time = time.perf_counter()

                                self._merge_feedback_id = new_id

                            self._locked = False

                            self._locked_obj_id = None

                            self._lock_right_origin = None

                            self._lock_obj_origin = None

                            self._lock_scale_origin = None

                            self._reset_merge()

                            self.scene.selected_id = None

                            self.current_state = InteractionState.HOVER

                            self._prev_state = InteractionState.HOVER

                            self._cursor_history.clear()

                            self._merge_release_cooldown = time.perf_counter()

                        elif self.gesture_left is Gesture.OPEN_PALM:

                            self._merge_phase = 2

                            self._merge_manual_cursor_pos = None

                            print("[Air3D] MANUAL placement cancelled → back to gallery")


                # --------------------------------------------------------------
                # UNMERGE mode
                # --------------------------------------------------------------
                elif in_unmerge and self._unmerge_phase == 1:

                    if (

                        self.gesture_right is Gesture.FIST

                        and self._prev_gesture_right is not Gesture.FIST

                        and self._unmerge_comp_count > 2

                    ):

                        self._unmerge_comp_idx = (

                            (self._unmerge_comp_idx % (self._unmerge_comp_count - 1)) + 1

                        )

                        print(

                            f"[Air3D] UNMERGE — selected component "

                            f"{self._unmerge_comp_idx}/{self._unmerge_comp_count - 1}"

                        )

                    elif (

                        self.gesture_right is Gesture.PINCH

                        and self._prev_gesture_right is not Gesture.PINCH

                    ):

                        result = self.scene.unmerge_object_component(

                            self._locked_obj_id, self._unmerge_comp_idx

                        )

                        if result is not None:

                            id_a, id_b = result

                            print(f"[Air3D] SPLIT {self._locked_obj_id} comp[{self._unmerge_comp_idx}] → {id_a}, {id_b}")

                            self._split_feedback_time = time.perf_counter()

                            self._split_feedback_ids = (id_a, id_b)

                            self._contain_split_objects(id_a, id_b)

                        else:

                            print(f"[Air3D] Object {self._locked_obj_id} has no merge to break")

                        self._locked = False

                        self._locked_obj_id = None

                        self._lock_right_origin = None

                        self._lock_obj_origin = None

                        self._lock_scale_origin = None

                        self._unmerge_phase = 0

                        self._unmerge_comp_idx = 1

                        self._unmerge_comp_count = 0

                        self.scene.selected_id = None

                        self.current_state = InteractionState.HOVER

                        self._prev_state = InteractionState.HOVER

                        self._cursor_history.clear()

                    elif self.gesture_left is Gesture.OPEN_PALM:

                        self._locked = False

                        self._locked_obj_id = None

                        self._lock_right_origin = None

                        self._lock_obj_origin = None

                        self._lock_scale_origin = None

                        self._unmerge_phase = 0

                        self._unmerge_comp_idx = 1

                        self._unmerge_comp_count = 0

                        self.scene.selected_id = None

                        self.current_state = InteractionState.HOVER

                        print("[Air3D] UNMERGE cancelled")


                # --------------------------------------------------------------
                # Normal locked interactions (OBJECT mode, etc.)
                # --------------------------------------------------------------
                elif not in_merge:

                    # Right FIST → delete
                    if (

                        self.gesture_right is Gesture.FIST

                        and self._prev_gesture_right is not Gesture.FIST

                        and not self._focus_active

                    ):

                        self.scene.remove_object(self._locked_obj_id)

                        print(f"[Air3D] DELETED object {self._locked_obj_id} (right FIST)")

                        self._locked = False

                        self._locked_obj_id = None

                        self._lock_right_origin = None

                        self._lock_obj_origin = None

                        self._lock_scale_origin = None

                        self.scene.selected_id = None

                        self.current_state = InteractionState.HOVER

                    # Right FOUR → switch to EDIT (one-way, never drops to VIEW)
                    elif (

                        self.gesture_right is Gesture.FOUR

                        and self._prev_gesture_right is not Gesture.FOUR

                    ):

                        if self.tool_manager.app_mode is AppMode.VIEW:

                            new_am = self.tool_manager.toggle_app_mode()

                            print(f"[Air3D] Switched to {new_am.name} via right FOUR")

                        else:

                            print(f"[Air3D] Already in EDIT — staying in EDIT")

                        print(f"[Air3D] UNLOCKED object {self._locked_obj_id}")

                        self._locked = False

                        self._locked_obj_id = None

                        self._lock_right_origin = None

                        self._lock_obj_origin = None

                    # Left THUMB_UP → clone
                    if (

                        self.gesture_left is Gesture.THUMB_UP

                        and self._prev_gesture_left is not Gesture.THUMB_UP

                        and not self._focus_active

                        and self._locked_obj_id is not None

                    ):

                        new_clone_id = self.scene.duplicate_object(self._locked_obj_id)

                        if new_clone_id is not None:

                            cloned = self.scene.get(new_clone_id)

                            if cloned is not None:

                                cloned.position = cloned.position + np.array([0.5, 0.3, 0.0], dtype=np.float32)

                                cloned.display_position = cloned.position.copy()

                            self._clone_feedback_time = time.perf_counter()

                            self._clone_feedback_id = new_clone_id

                            print(f"[Air3D] CLONED {self._locked_obj_id} → {new_clone_id}  [L-THUMB_UP]")

                        self._lock_scale_origin = None

                    # Focus-mode scale (Right PINCH while focused)
                    if (

                        self._focus_active

                        and self.gesture_right is Gesture.PINCH

                        and self.left_hand is not None

                        and self.right_hand is not None

                    ):

                        tip_l: Landmark = self.left_hand[8]

                        tip_r: Landmark = self.right_hand[8]

                        cur_dist = HandDetector.get_distance(tip_l, tip_r, use_pixel=True)

                        if self._lock_scale_origin is None:

                            self._lock_scale_origin = cur_dist if cur_dist > 1e-3 else 1.0

                            self._lock_scale_base = locked_obj.scale

                        else:

                            raw_scale = cur_dist / self._lock_scale_origin

                            locked_obj.scale = max(0.2, min(5.0, self._lock_scale_base * raw_scale))

                            self._focus_transform._pre_focus_scale = locked_obj.scale

                    # Right TWO → enter / exit focus mode
                    elif self.gesture_right is Gesture.TWO:

                        self._lock_scale_origin = None

                        if (

                            self._focus_active

                            and self._focus_obj_id == self._locked_obj_id

                            and self.gesture_left is Gesture.TWO

                        ):

                            self._exit_focus_mode()

                            self.current_state = InteractionState.GRAB

                        elif not self._focus_active:

                            if self._prev_gesture_right is not Gesture.TWO:

                                locked_obj = self.scene.get(self._locked_obj_id)

                                if locked_obj is not None:

                                    self._focus_active = True

                                    self._focus_obj_id = self._locked_obj_id

                                    self._focus_axis = 'horizontal'

                                    self._focus_controller.enter(locked_obj.rotation)

                                    self._focus_transform.enter(locked_obj.model_matrix)

                                    print(f"[Air3D] FOCUS MODE entered — axis: {self._focus_axis}")

                            self.current_state = InteractionState.FOCUS

                    # Right PINCH (non-focus) → scale
                    elif self.gesture_right is Gesture.PINCH:

                        if self.left_hand is not None and self.right_hand is not None:

                            tip_l: Landmark = self.left_hand[8]

                            tip_r: Landmark = self.right_hand[8]

                            cur_dist = HandDetector.get_distance(

                                tip_l, tip_r, use_pixel=True,

                            )

                            if self._lock_scale_origin is None:

                                self._lock_scale_origin = (

                                    cur_dist if cur_dist > 1e-3 else 1.0

                                )

                            else:

                                raw_scale = cur_dist / self._lock_scale_origin

                                locked_obj.scale = max(

                                    0.2, min(5.0, self._lock_scale_base * raw_scale)

                                )

                    # Default → translate
                    else:

                        self._lock_scale_origin = None

                        if (

                            self.right_hand is not None

                            and self._lock_right_origin is not None

                            and self._lock_obj_origin is not None

                            and not self._focus_active

                        ):

                            hand_delta = self.active_cursor - self._lock_right_origin

                            locked_obj.position = self._lock_obj_origin + hand_delta


                # Both THUMB_UP → cycle render mode
                if (

                    self.gesture_right is Gesture.THUMB_UP

                    and self.gesture_left is Gesture.THUMB_UP

                    and not (self._prev_gesture_right is Gesture.THUMB_UP

                             and self._prev_gesture_left is Gesture.THUMB_UP)

                ):

                    new_rm = self.renderer.cycle_render_mode()

                    print(f"[Air3D] Render mode → {new_rm.name}  [BOTH THUMB_UP gesture]")


                # Focus mode update
                if (

                    self._focus_active

                    and self._focus_obj_id == self._locked_obj_id

                ):

                    fo = self.scene.get(self._focus_obj_id)

                    if fo is not None:

                        if (

                            self.gesture_left is Gesture.FIST

                            and self._prev_gesture_left is not Gesture.FIST

                        ):

                            _axis_cycle = ['horizontal', 'vertical', 'diagonal_a', 'diagonal_b']

                            _idx = _axis_cycle.index(self._focus_axis)

                            self._focus_axis = _axis_cycle[(_idx + 1) % len(_axis_cycle)]

                            print(f"[Air3D] FOCUS axis -> {self._focus_axis}")

                        if self.right_hand is not None:

                            tip_r: Landmark = self.right_hand[8]

                            rot_mat = self._focus_controller.update(

                                tip_r.gl_x, tip_r.gl_y,

                                self._focus_axis,

                                self.dt,

                            )

                            fo.rotation = rot_mat

                        from src.interaction.transform_controller import build_model_matrix as _bmm

                        _clean_model = _bmm(fo.position, fo.scale)

                        fo._focus_matrix = self._focus_transform.apply(

                            _clean_model,

                            fo.rotation,

                            self.dt,

                        )

            self._prev_gesture_left  = self.gesture_left

            self._prev_gesture_right = self.gesture_right

            self._prev_hangloose_right = self.gesture_right is Gesture.HANGLOOSE

            return  # early-return: locked path done

        # ------------------------------------------------------------------
        # UNLOCKED path — mode switching + BUILD + render cycle
        # ------------------------------------------------------------------

        mode_changed = self.tool_manager.update(self.gesture_right, self.gesture_left)

        if mode_changed:

            am = self.tool_manager.app_mode

            tm = self.tool_manager.mode

            print(f"[Air3D] App mode → {am.name}, Tool → {tm.name}")

        cur_mode = self.tool_manager.mode

        if app_mode is AppMode.EDIT and cur_mode is ToolMode.BUILD:

            if (

                self.gesture_right is Gesture.FIST

                and self._prev_gesture_right is not Gesture.FIST

            ):

                new_prim = self.tool_manager.cycle_primitive()

                print(f"[Air3D] Primitive → {new_prim.name}")

            if (

                self.gesture_left is Gesture.PINCH

                and self._prev_gesture_left is not Gesture.PINCH

            ):

                self._spawn_primitive(self.tool_manager.primitive)

                print(f"[Air3D] Spawned {self.tool_manager.primitive.name}")

        self.current_state = InteractionState.HOVER

        # Both THUMB_UP → cycle render mode
        if (

            self.gesture_right is Gesture.THUMB_UP

            and self.gesture_left is Gesture.THUMB_UP

            and not (self._prev_gesture_right is Gesture.THUMB_UP

                     and self._prev_gesture_left is Gesture.THUMB_UP)

        ):

            new_rm = self.renderer.cycle_render_mode()

            print(f"[Air3D] Render mode → {new_rm.name}  [BOTH THUMB_UP gesture]")

        # Right HANGLOOSE → export scene
        hangloose_r = self.gesture_right is Gesture.HANGLOOSE

        _now = time.perf_counter()

        if (

            hangloose_r

            and not self._prev_hangloose_right

            and (_now - self._last_export_time) >= 5.0

        ):

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            fname = f"air3d_scene_{stamp}"

            exported = Exporter.export_to_blend(

                self.scene,

                f"exports/{fname}.blend",

            )

            if exported:

                self._export_notif.trigger(exported, export_type="SCENE")

                self._last_export_time = _now

                print(f"[Air3D] SCENE EXPORT → exports/{exported}  [R-HANGLOOSE]")

        self._prev_hangloose_right = hangloose_r

        self._prev_gesture_left  = self.gesture_left

        self._prev_gesture_right = self.gesture_right


    # -----------------------------------------------------------------------
    # World bounds helpers
    # -----------------------------------------------------------------------
    _WB_X: float = 4.2
    _WB_Y: float = 2.8
    _WB_Z_MIN: float = -1.2
    _WB_Z_MAX: float = 3.2

    def _contain_split_objects(self, *obj_ids: int) -> None:
        """After an unmerge, ensure both pieces land inside the reachable zone."""
        for sid in obj_ids:
            so = self.scene.get(sid)
            if so is None:
                continue
            p = so.position.copy()
            mesh_radius: float = 0.0
            if so.mesh is not None:
                try:
                    verts = np.asarray(so.mesh.vertices)
                    if verts.size > 0:
                        mesh_radius = float(np.max(np.linalg.norm(verts, axis=1))) * abs(so.scale)
                except Exception:
                    pass
            r = mesh_radius
            wb_x = max(0.0, self._WB_X - r)
            wb_y = max(0.0, self._WB_Y - r)
            wb_z_max = self._WB_Z_MAX - r
            wb_z_min = self._WB_Z_MIN + r
            if wb_z_min > wb_z_max:
                wb_z_min = (self._WB_Z_MIN + self._WB_Z_MAX) / 2
                wb_z_max = wb_z_min
            if   p[0] >  wb_x:   p[0] =  wb_x  - (p[0] -  wb_x)
            elif p[0] < -wb_x:   p[0] = -wb_x  + (-wb_x - p[0])
            if   p[1] >  wb_y:   p[1] =  wb_y  - (p[1] -  wb_y)
            elif p[1] < -wb_y:   p[1] = -wb_y  + (-wb_y - p[1])
            if   p[2] >  wb_z_max: p[2] = wb_z_max - (p[2] - wb_z_max)
            elif p[2] <  wb_z_min: p[2] = wb_z_min + (wb_z_min - p[2])
            p[0] = float(np.clip(p[0], -wb_x,    wb_x))
            p[1] = float(np.clip(p[1], -wb_y,    wb_y))
            p[2] = float(np.clip(p[2],  wb_z_min, wb_z_max))
            so.position = p
            so.display_position = p.copy()


    # -----------------------------------------------------------------------
    # Import helpers
    # -----------------------------------------------------------------------

    def _load_imports_folder(self, *, silent: bool = False) -> None:

        from pathlib import Path

        from src.utils.importer import IMPORT_COLOR

        paths = Importer.scan_folder("imports")

        new_paths = [p for p in paths if str(p) not in self._imported_paths]

        if not new_paths:

            if not silent:

                print("[Air3D] imports/ — no new .obj files found.")

            return

        loaded_count = 0

        last_name = ""

        for path in new_paths:

            mesh = Importer.load_obj(path)

            if mesh is None:

                continue

            x_offset = loaded_count * 2.5

            pos = np.array([x_offset, 0.0, 0.0], dtype=np.float32)

            self.scene.add_object(mesh, position=pos, color=IMPORT_COLOR)

            self._imported_paths.add(str(path))

            loaded_count += 1

            last_name = path.name

        if loaded_count > 0:

            print(f"[Air3D] Imported {loaded_count} OBJ file(s) from imports/")

            if not silent:

                self._import_notif.trigger(last_name, count=loaded_count)

        else:

            if not silent:

                print("[Air3D] imports/ scan: no meshes could be loaded.")


    def _load_startup_files(self) -> None:

        from pathlib import Path

        from src.utils.importer import IMPORT_COLOR

        startup_folder = Path("assets/startup")

        startup_folder.mkdir(parents=True, exist_ok=True)

        paths = Importer.scan_folder(startup_folder)

        if not paths:

            print("[Air3D] assets/startup/ — no .obj files found.")

            return

        loaded_count = 0

        for path in paths:

            mesh = Importer.load_obj(path)

            if mesh is None:

                continue

            pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)

            self.scene.add_object(mesh, position=pos, color=IMPORT_COLOR)

            loaded_count += 1

            print(f"[Air3D] Auto-loaded '{path.name}' from assets/startup/")

        if loaded_count > 0:

            print(f"[Air3D] Auto-loaded {loaded_count} OBJ file(s) from assets/startup/")


    # -----------------------------------------------------------------------

    def _fling(self) -> None:

        in_merge_or_unmerge = (

            self.tool_manager.app_mode is AppMode.EDIT

            and self.tool_manager.mode in (ToolMode.MERGE, ToolMode.UNMERGE)

        )

        if (

            not in_merge_or_unmerge

            and self._prev_state is InteractionState.GRAB

            and self.current_state is InteractionState.HOVER

            and self.scene.selected_id is not None

        ):

            velocity: float = 0.0

            if len(self._cursor_history) >= 2:

                t0, p0 = self._cursor_history[0]

                t1, p1 = self._cursor_history[-1]

                elapsed = t1 - t0

                if elapsed > 0:

                    velocity = float(np.linalg.norm(p1 - p0)) / elapsed

            flung = self.scene.check_fling(self.scene.selected_id, velocity)

            if flung:

                print(f"[Air3D] Object flung at {velocity:.1f} u/s — deleted!")

        self._prev_state = self.current_state


    def _transform(self) -> None:

        if self._locked:

            return

        in_merge_or_unmerge = (

            self.tool_manager.app_mode is AppMode.EDIT

            and self.tool_manager.mode in (ToolMode.MERGE, ToolMode.UNMERGE)

        )

        if in_merge_or_unmerge:

            return

        active_obj = (

            self.scene.get(self.scene.selected_id)

            if self.scene.selected_id is not None

            else self.scene.get(self.nearest_id) if self.nearest_id is not None

            else None

        )

        if active_obj is not None:

            if self.current_state is InteractionState.GRAB and self._result is not None:

                active_obj.position = _lerp3(

                    active_obj.position, self._result.target_position, _OBJ_LERP,

                )

                if self.right_hand is not None:

                    target_rot = apply_pinch_rotation(

                        np.eye(4, dtype=np.float32), self.right_hand,

                    )

                    if active_obj.rotation is not None:

                        active_obj.rotation = (

                            active_obj.rotation * (1.0 - _ROTATION_SENSITIVITY)

                            + target_rot * _ROTATION_SENSITIVITY

                        ).astype(np.float32)

                    else:

                        active_obj.rotation = target_rot

            elif self.current_state is InteractionState.ROTATE:

                if self.right_hand is not None:

                    target_rot = apply_rotation(

                        np.eye(4, dtype=np.float32), self.right_hand,

                    )

                    if active_obj.rotation is not None:

                        active_obj.rotation = (

                            active_obj.rotation * (1.0 - _ROTATION_SENSITIVITY)

                            + target_rot * _ROTATION_SENSITIVITY

                        ).astype(np.float32)

                    else:

                        active_obj.rotation = target_rot

        if (

            self.left_hand is not None

            and self.right_hand is not None

            and active_obj is not None

        ):

            scale_factor = self.scaler.update(

                self.left_hand, self.right_hand, self.gesture_left, self.gesture_right,

            )

            if scale_factor is not None:

                active_obj.scale = scale_factor

        else:

            self.scaler.reset()


    def _lerp(self) -> None:

        for obj in self.scene.objects:

            obj.display_position = _lerp3(

                obj.display_position, obj.position, _OBJ_LERP,

            )


    def _keys(self) -> bool:

        win = self.renderer._window

        if win is None:

            return True

        ctrl = (

            glfw.get_key(win, glfw.KEY_LEFT_CONTROL) == glfw.PRESS

            or glfw.get_key(win, glfw.KEY_RIGHT_CONTROL) == glfw.PRESS

        )

        if ctrl:

            if glfw.get_key(win, glfw.KEY_Z) == glfw.PRESS:

                if self.scene.undo():

                    print("[Air3D] Undo")

            if glfw.get_key(win, glfw.KEY_Y) == glfw.PRESS:

                if self.scene.redo():

                    print("[Air3D] Redo")

        s_now = glfw.get_key(win, glfw.KEY_S) == glfw.PRESS

        if s_now and not self._prev_s:

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            Exporter.export_to_obj(self.scene, f"exports/scene_{stamp}.obj")

            Exporter.export_to_stl(self.scene, f"exports/scene_{stamp}.stl")

        self._prev_s = s_now

        r_now = glfw.get_key(win, glfw.KEY_R) == glfw.PRESS

        if r_now and not self._prev_r:

            new_mode = self.renderer.cycle_render_mode()

            print(f"[Air3D] Render mode → {new_mode.name}")

        self._prev_r = r_now

        p_now = glfw.get_key(win, glfw.KEY_P) == glfw.PRESS

        if p_now and not self._prev_p:

            self.show_profiler = not self.show_profiler

            state = "ON" if self.show_profiler else "OFF"

            print(f"[Air3D] Profiler overlay → {state}")

        self._prev_p = p_now

        g_now = glfw.get_key(win, glfw.KEY_G) == glfw.PRESS

        if g_now and not self._prev_g:

            self.show_gesture_guide = not self.show_gesture_guide

            state = "ON" if self.show_gesture_guide else "OFF"

            print(f"[Air3D] Gesture guide → {state}")

        self._prev_g = g_now

        i_now = glfw.get_key(win, glfw.KEY_I) == glfw.PRESS

        if i_now and not self._prev_i:

            self._load_imports_folder(silent=False)

        self._prev_i = i_now

        d_now = glfw.get_key(win, glfw.KEY_D) == glfw.PRESS

        if d_now and not self._prev_d:

            if self.scene.selected_id is not None:

                new_id = self.scene.duplicate_object(self.scene.selected_id)

                if new_id is not None:

                    print(f"[Air3D] Duplicated → id {new_id}")

                    self._clone_feedback_time = time.perf_counter()

                    self._clone_feedback_id = new_id

        self._prev_d = d_now

        m_now = glfw.get_key(win, glfw.KEY_M) == glfw.PRESS

        if m_now and not self._prev_m:

            sel = self.scene.selected_id

            if sel is not None and self.nearest_id is not None and sel != self.nearest_id:

                merged_id = self.scene.merge_objects(sel, self.nearest_id)

                if merged_id is not None:

                    print(f"[Air3D] Merged into → id {merged_id}")

        self._prev_m = m_now

        u_now = glfw.get_key(win, glfw.KEY_U) == glfw.PRESS

        if u_now and not self._prev_u:

            sel = self.scene.selected_id

            if sel is not None:

                result = self.scene.unmerge_object(sel)

                if result is not None:

                    id_a, id_b = result

                    print(f"[Air3D] Unmerged {sel} → {id_a}, {id_b}")

                    self.scene.selected_id = id_a

                    self._split_feedback_time = time.perf_counter()

                    self._split_feedback_ids = (id_a, id_b)

                    self._contain_split_objects(id_a, id_b)

                else:

                    print(f"[Air3D] Object {sel} has no merge to break")

        self._prev_u = u_now

        tab_now = glfw.get_key(win, glfw.KEY_TAB) == glfw.PRESS

        if tab_now and not self._prev_tab:

            new_am = self.tool_manager.toggle_app_mode()

            print(f"[Air3D] App mode (key) → {new_am.name}")

        self._prev_tab = tab_now

        _NUM_KEY_MODE = {

            glfw.KEY_1: ToolMode.OBJECT,

            glfw.KEY_2: ToolMode.MERGE,

            glfw.KEY_3: ToolMode.BUILD,

            glfw.KEY_4: ToolMode.UNMERGE,

        }

        for key, mode in _NUM_KEY_MODE.items():

            if glfw.get_key(win, key) == glfw.PRESS:

                if self.tool_manager.app_mode is not AppMode.EDIT:

                    self.tool_manager.set_app_mode(AppMode.EDIT)

                if self.tool_manager.mode is not mode:

                    self.tool_manager._mode = mode

                    print(f"[Air3D] Tool mode (key) → {mode.name}")

                break

        if glfw.get_key(win, glfw.KEY_Q) == glfw.PRESS:

            return False

        if glfw.get_key(win, glfw.KEY_ESCAPE) == glfw.PRESS:

            return False

        return True


    def _decide_cursor_look(self) -> None:

        if self._locked:

            if self.gesture_right is Gesture.PINCH:

                self.cursor_color = _CURSOR_PINCH

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            elif self.gesture_right is Gesture.FIST:

                self.cursor_color = _CURSOR_FIST

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            else:

                self.cursor_color = _CURSOR_LOCKED

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            return

        app_mode = self.tool_manager.app_mode

        if app_mode is AppMode.VIEW:

            if self.current_state is InteractionState.FOCUS:

                self.cursor_color = _CURSOR_FOCUS

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            elif self.current_state is InteractionState.ROTATE:

                self.cursor_color = _CURSOR_ROTATE

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            elif self.gesture_right is Gesture.PINCH:

                self.cursor_color = _CURSOR_PINCH

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            elif self.gesture_right is Gesture.OPEN_PALM:

                self.cursor_color = _CURSOR_OPEN

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            else:

                self.cursor_color = _CURSOR_VIEW

                self.cursor_scale = _CURSOR_SCALE_IDLE

        else:

            mode_color = _CURSOR_MODE.get(self.tool_manager.mode, _CURSOR_NONE)

            if self.gesture_right is Gesture.PINCH:

                self.cursor_color = _CURSOR_PINCH

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            elif self.gesture_right is Gesture.FIST:

                if self.tool_manager.mode is ToolMode.BUILD:

                    self.cursor_color = _CURSOR_FIST

                    self.cursor_scale = _CURSOR_SCALE_ACTIVE

                else:

                    self.cursor_color = mode_color

                    self.cursor_scale = _CURSOR_SCALE_IDLE

            elif self.gesture_right is Gesture.OPEN_PALM:

                self.cursor_color = _CURSOR_OPEN

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            elif self.gesture_right in (Gesture.ONE, Gesture.TWO, Gesture.THREE):

                self.cursor_color = mode_color

                self.cursor_scale = _CURSOR_SCALE_ACTIVE

            else:

                self.cursor_color = mode_color

                self.cursor_scale = _CURSOR_SCALE_IDLE


    def _overlay(self) -> None:

        self.profiler.begin_overlay()
        assert self.frame is not None

        _show_hand_overlay = False

        if _show_hand_overlay:

            _glow_phase = 0.5 + 0.5 * math.sin(time.perf_counter() * 3.5)

            if self.left_hand is not None:

                draw_holographic_hand(self.frame, self.left_hand,

                                      glow_phase=_glow_phase,

                                      color_base=(180, 220, 255))

            if self.right_hand is not None:

                draw_holographic_hand(self.frame, self.right_hand,

                                      glow_phase=_glow_phase,

                                      color_base=(255, 200, 120))

        total_v, total_f = self.scene.total_geometry()

        merge_target_info = ""

        if self._merge_phase == 2 and self._merge_gallery:

            slot = self._merge_gallery[self._merge_gallery_idx]

            if slot.is_cancel:

                merge_target_info = "CANCEL"

            elif slot.is_manual:

                merge_target_info = "MANUAL (free placement)"

            elif slot.is_group:

                face_l = _FACE_LABELS[slot.face_idx]

                merge_target_info = f"GROUP face {face_l}"

            else:

                face_l = _FACE_LABELS[slot.face_idx]

                merge_target_info = f"Comp#{slot.component_idx} face {face_l}"

        _draw_hud(

            self.frame, self.fps, self.current_state, self.gesture_right,

            self.scene.selected_id, total_v, total_f, len(self.scene),

            render_mode=self.renderer.render_mode,

            tool_mode=self.tool_manager.mode,

            primitive=self.tool_manager.primitive,

            app_mode=self.tool_manager.app_mode,

            locked=self._locked,

            gesture_left=self.gesture_left,

            merge_phase=self._merge_phase,

            unmerge_phase=self._unmerge_phase,

            unmerge_comp_idx=self._unmerge_comp_idx,

            unmerge_comp_count=self._unmerge_comp_count,

            merge_face=_FACE_LABELS[self._merge_active_face] if self._merge_phase == 2 else "",

            merge_target_info=merge_target_info,

        )

        self.advanced_hud.draw(

            self.frame,

            self.tool_manager.mode,

            self.gesture_right,

            self.tool_manager.primitive,

            self.current_state,

            app_mode=self.tool_manager.app_mode,

            selected_id=self.scene.selected_id,

            num_objects=len(self.scene),

            total_verts=total_v,

            total_faces=total_f,

            focus_active=self._focus_active,

            focus_axis=self._focus_axis,

        )

        self.advanced_hud.draw_hand_boxes(

            self.frame,

            self.left_hand,

            self.right_hand,

            gesture_left=self.gesture_left,

            gesture_right=self.gesture_right,

            focus_active=self._focus_active,

            tool_mode=self.tool_manager.mode,

        )

        if self.show_gesture_guide:

            AdvancedHUD.draw_gesture_guide(self.frame)

        if self.show_profiler:

            self.profiler.draw_graph(self.frame)

        selected_obj = self.scene.selected_object

        self.spatial.draw(self.frame, selected_obj, self.view, self.proj)

        # ------------------------------------------------------------------
        # Banner frame (notifications drawn on separate layer, composited last)
        # ------------------------------------------------------------------
        fh_f0, fw_f0 = self.frame.shape[:2]

        if (

            self._banner_frame is None

            or self._banner_frame.shape[:2] != (fh_f0, fw_f0)

        ):

            self._banner_frame = np.zeros((fh_f0, fw_f0, 3), dtype=np.uint8)

        else:

            self._banner_frame[:] = 0

        _real_frame = self.frame

        self.frame = self._banner_frame

        # ---- SPLIT feedback ----
        split_elapsed = time.perf_counter() - self._split_feedback_time

        if split_elapsed < self._SPLIT_FEEDBACK_DURATION:

            fh_f, fw_f = self.frame.shape[:2]

            t = split_elapsed / self._SPLIT_FEEDBACK_DURATION

            alpha = 1.0 if t < 0.7 else max(0.0, 1.0 - (t - 0.7) / 0.3)

            banner_h = 60

            banner_y = fh_f // 2 - banner_h // 2

            roi = self.frame[banner_y:banner_y + banner_h, 0:fw_f]

            if roi.size > 0:

                bg_overlay = np.full_like(roi, (30, 15, 15))

                blend = max(0.15, 0.55 * alpha)

                cv2.addWeighted(bg_overlay, blend, roi, 1.0 - blend, 0, dst=roi)

            pulse = 0.5 + 0.5 * np.sin(split_elapsed * 8.0)

            border_intensity = int(150 + 105 * pulse * alpha)

            border_clr = (80, 80, border_intensity)

            cv2.rectangle(self.frame,

                          (0, banner_y), (fw_f - 1, banner_y + banner_h - 1),

                          border_clr, 2)

            split_text = "SPLIT COMPLETE"

            text_alpha = int(255 * alpha)

            text_clr = (text_alpha, text_alpha, text_alpha)

            (tw, th), _ = cv2.getTextSize(

                split_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)

            tx = (fw_f - tw) // 2

            ty = banner_y + banner_h // 2 + th // 2

            cv2.putText(self.frame, split_text, (tx, ty),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,

                        (80, 80, min(255, int(255 * alpha))), 2, cv2.LINE_AA)

            arrow_spread = int(40 + 80 * t)

            cx = fw_f // 2

            cy = banner_y + banner_h // 2

            cv2.arrowedLine(self.frame,

                            (cx, cy), (cx - arrow_spread, cy),

                            (80, 80, min(255, int(200 * alpha))), 2,

                            tipLength=0.3)

            cv2.arrowedLine(self.frame,

                            (cx, cy), (cx + arrow_spread, cy),

                            (80, 80, min(255, int(200 * alpha))), 2,

                            tipLength=0.3)

            id_a, id_b = self._split_feedback_ids

            for oid in (id_a, id_b):

                obj = self.scene.get(oid)

                if obj is not None:

                    scr = world_to_screen(

                        obj.display_position, self.view, self.proj,

                        fw_f, fh_f)

                    if scr is not None:

                        ring_r = int(30 + 15 * pulse)

                        ring_alpha = int(200 * alpha)

                        cv2.circle(self.frame, scr, ring_r,

                                   (80, 80, ring_alpha), 2)

        # ---- MERGE feedback ----
        merge_fb_elapsed = time.perf_counter() - self._merge_feedback_time

        if merge_fb_elapsed < self._MERGE_FEEDBACK_DURATION:

            fh_f, fw_f = self.frame.shape[:2]

            t_m = merge_fb_elapsed / self._MERGE_FEEDBACK_DURATION

            alpha_m = 1.0 if t_m < 0.7 else max(0.0, 1.0 - (t_m - 0.7) / 0.3)

            banner_h = 60

            banner_y = fh_f // 2 - banner_h // 2 - 70

            roi_m = self.frame[banner_y:banner_y + banner_h, 0:fw_f]

            if roi_m.size > 0:

                bg_overlay_m = np.full_like(roi_m, (15, 40, 15))

                blend_m = max(0.15, 0.55 * alpha_m)

                cv2.addWeighted(bg_overlay_m, blend_m, roi_m, 1.0 - blend_m, 0, dst=roi_m)

            pulse_m = 0.5 + 0.5 * np.sin(merge_fb_elapsed * 8.0)

            border_g = int(120 + 135 * pulse_m * alpha_m)

            cv2.rectangle(self.frame,

                          (0, banner_y), (fw_f - 1, banner_y + banner_h - 1),

                          (30, border_g, 30), 2)

            merge_text = "MERGE COMPLETE"

            (tw_m, th_m), _ = cv2.getTextSize(merge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)

            tx_m = (fw_f - tw_m) // 2

            ty_m = banner_y + banner_h // 2 + th_m // 2

            text_g = int(180 + 75 * alpha_m)

            cv2.putText(self.frame, merge_text, (tx_m, ty_m),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,

                        (30, text_g, 30), 2, cv2.LINE_AA)

            arrow_spread = int(80 - 40 * t_m)

            cx_m = fw_f // 2

            cy_m = banner_y + banner_h // 2

            arr_g = int(160 * alpha_m)

            cv2.arrowedLine(self.frame,

                            (cx_m - arrow_spread, cy_m), (cx_m - 15, cy_m),

                            (30, arr_g, 30), 2, tipLength=0.3)

            cv2.arrowedLine(self.frame,

                            (cx_m + arrow_spread, cy_m), (cx_m + 15, cy_m),

                            (30, arr_g, 30), 2, tipLength=0.3)

            merged_obj = self.scene.get(self._merge_feedback_id)

            if merged_obj is not None:

                scr_m = world_to_screen(

                    merged_obj.display_position, self.view, self.proj,

                    fw_f, fh_f)

                if scr_m is not None:

                    ring_r_m = int(35 + 15 * pulse_m)

                    cv2.circle(self.frame, scr_m, ring_r_m,

                               (30, int(200 * alpha_m), 30), 2)

        # Restore real frame for gallery overlay (drawn directly on camera feed)
        self.frame = _real_frame

        # ---- Merge gallery overlay ----
        if (

            self._merge_phase == 2

            and self._merge_gallery

            and self._merge_grid_cols > 0

            and self._merge_grid_rows > 0

        ):

            fh, fw = self.frame.shape[:2]

            now = time.perf_counter()

            hover_elapsed = now - self._merge_hover_start

            n_slots = len(self._merge_gallery)

            g_rows = self._merge_grid_rows

            g_cols = self._merge_grid_cols

            mg_x = fw * _GALLERY_MARGIN_X

            mg_y = fh * _GALLERY_MARGIN_Y

            u_w = fw - 2 * mg_x

            u_h = fh - 2 * mg_y

            cell_w = u_w / g_cols

            cell_h = u_h / g_rows

            # Per-cell alpha blend — avoids a full self.frame.copy()
            for gi, slot in enumerate(self._merge_gallery):

                row = gi // g_cols

                col = gi % g_cols

                x1 = int(mg_x + col * cell_w)

                y1 = int(mg_y + row * cell_h)

                x2 = int(mg_x + (col + 1) * cell_w)

                y2 = int(mg_y + (row + 1) * cell_h)

                is_active = (gi == self._merge_gallery_idx)

                if is_active:

                    pulse = 0.5 + 0.5 * np.sin(hover_elapsed * 5.0)

                    if slot.is_cancel:

                        bg_clr = (

                            int(20 + 30 * pulse),

                            int(20 + 30 * pulse),

                            int(60 + 100 * pulse),

                        )

                    else:

                        bg_clr = (

                            int(40 + 80 * pulse),

                            int(70 + 80 * pulse),

                            int(30 + 50 * pulse),

                        )

                elif slot.is_cancel:

                    bg_clr = (25, 25, 55)

                else:

                    bg_clr = (35, 35, 35)

                # Blend only the cell ROI instead of the whole frame
                cell_roi = self.frame[y1:y2, x1:x2]
                if cell_roi.size > 0:
                    bg_fill = np.full_like(cell_roi, bg_clr)
                    cv2.addWeighted(bg_fill, 0.4, cell_roi, 0.6, 0, dst=cell_roi)

            for gi, slot in enumerate(self._merge_gallery):

                row = gi // g_cols

                col = gi % g_cols

                x1 = int(mg_x + col * cell_w)

                y1 = int(mg_y + row * cell_h)

                x2 = int(mg_x + (col + 1) * cell_w)

                y2 = int(mg_y + (row + 1) * cell_h)

                is_active = (gi == self._merge_gallery_idx)

                if is_active:

                    if slot.is_cancel:

                        border_clr = (80, 80, 255)

                        text_clr = (80, 80, 255)

                    else:

                        border_clr = (80, 255, 255)

                        text_clr = (80, 255, 255)

                    bw = 3

                    font_scale = 0.6

                    thickness = 2

                elif slot.is_cancel:

                    border_clr = (60, 60, 160)

                    text_clr = (100, 100, 200)

                    bw = 1

                    font_scale = 0.48

                    thickness = 1

                else:

                    border_clr = (100, 100, 100)

                    text_clr = (180, 180, 180)

                    bw = 1

                    font_scale = 0.48

                    thickness = 1

                cv2.rectangle(self.frame, (x1, y1), (x2, y2),

                              border_clr, bw)

                label = slot.label

                (tw, th), baseline = cv2.getTextSize(

                    label, cv2.FONT_HERSHEY_SIMPLEX,

                    font_scale, thickness,

                )

                lx = int((x1 + x2) / 2 - tw / 2)

                ly = y2 - 10

                cv2.putText(

                    self.frame, label, (max(x1 + 2, lx), ly),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    font_scale, text_clr, thickness,

                    cv2.LINE_AA,

                )

                if is_active:

                    ring_clr = (80, 80, 255) if slot.is_cancel else (80, 255, 255)

                    cx = int((x1 + x2) / 2)

                    cy = int((y1 + y2) / 2)

                    pulse_r = int(

                        min(cell_w, cell_h) * 0.25

                        + 8 * np.sin(hover_elapsed * 5.0)

                    )

                    cv2.circle(self.frame, (cx, cy), pulse_r,

                               ring_clr, 2)

            idx_label = f"{self._merge_gallery_idx + 1}/{n_slots}"

            instr = (f"Hover to select ({idx_label})  "

                     f"|  L-FIST to confirm  |  Hover CANCEL to abort")

            (iw, ih), _ = cv2.getTextSize(

                instr, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2,

            )

            ix = (fw - iw) // 2

            iy = max(25, int(mg_y * 0.7))

            cv2.putText(self.frame, instr, (ix, iy),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,

                        (80, 255, 200), 2, cv2.LINE_AA)

        # Switch back to banner frame for notifications
        self.frame = self._banner_frame

        self._export_notif.draw(self.frame)

        self._import_notif.draw(self.frame)

        self._import_menu.draw(self.frame)

        # ---- CLONE feedback ----
        clone_fb_elapsed = time.perf_counter() - self._clone_feedback_time

        if clone_fb_elapsed < self._CLONE_FEEDBACK_DURATION:

            fh_f, fw_f = self.frame.shape[:2]

            t_c = clone_fb_elapsed / self._CLONE_FEEDBACK_DURATION

            alpha_c = 1.0 if t_c < 0.65 else max(0.0, 1.0 - (t_c - 0.65) / 0.35)

            banner_h = 52

            banner_y = fh_f // 2 - banner_h // 2 + 80

            roi_c = self.frame[banner_y:banner_y + banner_h, 0:fw_f]

            if roi_c.size > 0:

                bg_c = np.full_like(roi_c, (40, 10, 50))

                cv2.addWeighted(bg_c, 0.6 * alpha_c, roi_c, 1.0 - 0.6 * alpha_c, 0, dst=roi_c)

            pulse_c = 0.5 + 0.5 * np.sin(clone_fb_elapsed * 10.0)

            border_v = int(100 + 155 * pulse_c * alpha_c)

            cv2.rectangle(self.frame,

                          (0, banner_y), (fw_f - 1, banner_y + banner_h - 1),

                          (border_v, 30, border_v), 2)

            clone_text = "CLONED!"

            (tw_c, th_c), _ = cv2.getTextSize(clone_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)

            tx_c = (fw_f - tw_c) // 2

            ty_c = banner_y + banner_h // 2 + th_c // 2

            txt_v = int(160 + 95 * alpha_c)

            cv2.putText(self.frame, clone_text, (tx_c, ty_c),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.85,

                        (txt_v, 40, txt_v), 2, cv2.LINE_AA)

            arr_spread = int(20 + 60 * t_c)

            cx_c = fw_f // 2

            cy_c = banner_y + banner_h // 2

            arr_v = int(140 * alpha_c)

            for ang in [30, 150, 210, 330]:

                import math as _m

                rad = _m.radians(ang)

                ex = cx_c + int(arr_spread * _m.cos(rad))

                ey = cy_c + int(arr_spread * _m.sin(rad))

                cv2.arrowedLine(self.frame, (cx_c, cy_c), (ex, ey),

                                (arr_v, 30, arr_v), 1, tipLength=0.4)

            clone_obj = self.scene.get(self._clone_feedback_id)

            if clone_obj is not None:

                scr_c = world_to_screen(clone_obj.display_position, self.view, self.proj,

                                        fw_f, fh_f)

                if scr_c is not None:

                    ring_c = int(30 + 10 * pulse_c)

                    cv2.circle(self.frame, scr_c, ring_c,

                               (int(200 * alpha_c), 30, int(200 * alpha_c)), 2)

        # ---- Manual placement instructions ----
        if self._merge_phase == 3:

            fh_p3, fw_p3 = self.frame.shape[:2]

            now_p3 = time.perf_counter()

            elapsed_p3 = now_p3 - self._merge_phase3_entry_time

            pulse_p3 = 0.5 + 0.5 * np.sin(elapsed_p3 * 5.0)

            instr_p3 = "MANUAL PLACEMENT  |  Move cursor to position  |  L-FIST = confirm  |  OPEN_PALM = back"

            (iw_p3, _), _ = cv2.getTextSize(

                instr_p3, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)

            ix_p3 = (fw_p3 - iw_p3) // 2

            iy_p3 = 30

            roi_p3 = self.frame[5:45, max(0, ix_p3 - 10):min(fw_p3, ix_p3 + iw_p3 + 10)]

            if roi_p3.size > 0:

                bg_p3 = np.full_like(roi_p3, (30, 40, 60))

                cv2.addWeighted(bg_p3, 0.7, roi_p3, 0.3, 0, dst=roi_p3)

            clr_p3 = (80, int(180 + 75 * pulse_p3), 255)

            cv2.putText(self.frame, instr_p3, (max(5, ix_p3), iy_p3),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.50,

                        clr_p3, 2, cv2.LINE_AA)

        # Composite banner onto alpha mask for OpenGL overlay.
        # Uses pre-allocated BGRA buffer to avoid per-frame np.dstack.
        if self._banner_frame is not None and self._banner_frame.any():
            fh_b, fw_b = self._banner_frame.shape[:2]
            # Lazily allocate / resize the reusable BGRA buffer
            if (
                self._banner_bgra_buf is None
                or self._banner_bgra_buf.shape[0] != fh_b
                or self._banner_bgra_buf.shape[1] != fw_b
            ):
                self._banner_bgra_buf = np.empty((fh_b, fw_b, 4), dtype=np.uint8)
                self._banner_alpha_buf = np.empty((fh_b, fw_b), dtype=np.uint8)

            # Copy BGR channels into BGRA buffer
            self._banner_bgra_buf[:, :, :3] = self._banner_frame
            # Alpha = max of B/G/R channels, thresholded to 0 or 255
            np.max(self._banner_frame, axis=2, out=self._banner_alpha_buf)
            np.minimum(self._banner_alpha_buf, 1, out=self._banner_alpha_buf)
            np.multiply(self._banner_alpha_buf, 255, out=self._banner_alpha_buf)
            self._banner_bgra_buf[:, :, 3] = self._banner_alpha_buf

            self._banner_frame_bgra = self._banner_bgra_buf
        else:
            self._banner_frame_bgra = None

        self.frame = _real_frame
        self.profiler.end_overlay()


    def _render(self) -> None:

        self.profiler.begin_render()

        _app_mode = self.tool_manager.app_mode

        in_merge = (

            _app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.MERGE

        )

        in_unmerge = (

            _app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.UNMERGE

        )

        self.renderer.prepare_frame()

        skip_bg_upload = self.profiler.last_render_ms > _BG_UPLOAD_SKIP_THRESHOLD_MS

        if not skip_bg_upload:

            self.renderer.draw_background(self.frame)

        _in_gallery = (

            self._merge_phase == 2

            and self._merge_gallery

            and self._locked_obj_id is not None

            and self._merge_partner_id is not None

        )

        _in_manual_place = (

            self._merge_phase == 3

            and self._locked_obj_id is not None

            and self._merge_partner_id is not None

        )

        if _in_gallery:

            base_obj = self.scene.get(self._locked_obj_id)

            partner_obj = self.scene.get(self._merge_partner_id)

            if base_obj is not None and partner_obj is not None:

                now = time.perf_counter()

                hover_elapsed = now - self._merge_hover_start

                pulse = 0.5 + 0.5 * np.sin(hover_elapsed * 6.0)

                s = self._gallery_preview_scale

                active_gi = self._merge_gallery_idx

                g_cols = self._merge_grid_cols

                active_row = active_gi // g_cols if g_cols > 0 else 0

                active_col = active_gi % g_cols if g_cols > 0 else 0

                for gi, slot in enumerate(self._merge_gallery):

                    is_active = (gi == active_gi)

                    r = gi // g_cols if g_cols > 0 else 0

                    c = gi % g_cols if g_cols > 0 else 0

                    nearby = (

                        abs(r - active_row) <= 1

                        and abs(c - active_col) <= 1

                    )

                    if not nearby and not is_active:

                        continue

                    if slot.is_cancel:

                        if self._cursor_mesh is not None:

                            cancel_scale = s * 0.6

                            cm = build_model_matrix(slot.center, cancel_scale)

                            cancel_alpha = (0.5 + 0.3 * pulse) if is_active else 0.2

                            self.renderer.render_ghost_mesh(

                                self._cursor_mesh, cm,

                                self.view, self.proj,

                                object_color=_GALLERY_CANCEL_COLOR,

                                alpha=cancel_alpha,

                            )

                    elif slot.is_manual:

                        a_model = build_model_matrix(slot.center, s)

                        if is_active:

                            self.renderer.render_mesh(

                                base_obj.mesh, a_model,

                                self.view, self.proj,

                                object_color=_GALLERY_HOVER_COLOR_A,

                                camera_position=self.camera.position,

                            )

                            ghost_model = build_model_matrix(

                                self.active_cursor, s,

                            )

                            self.renderer.render_ghost_mesh(

                                partner_obj.mesh, ghost_model,

                                self.view, self.proj,

                                object_color=(1.0, 1.0, 0.4),

                                alpha=0.35 + 0.2 * pulse,

                            )

                        else:

                            self.renderer.render_ghost_mesh(

                                base_obj.mesh, a_model,

                                self.view, self.proj,

                                object_color=_GALLERY_BASE_COLOR,

                                alpha=0.35,

                            )

                    else:

                        a_model = build_model_matrix(slot.center, s)

                        b_pos = slot.center + slot.b_offset * s

                        b_model = build_model_matrix(b_pos, s)

                        if is_active:

                            self.renderer.render_mesh(

                                base_obj.mesh, a_model,

                                self.view, self.proj,

                                object_color=_GALLERY_HOVER_COLOR_A,

                                camera_position=self.camera.position,

                            )

                            self.renderer.render_mesh(

                                partner_obj.mesh, b_model,

                                self.view, self.proj,

                                object_color=_GALLERY_HOVER_COLOR_B,

                                camera_position=self.camera.position,

                            )

                        else:

                            self.renderer.render_ghost_mesh(

                                base_obj.mesh, a_model,

                                self.view, self.proj,

                                object_color=_GALLERY_BASE_COLOR,

                                alpha=0.35,

                            )

                            self.renderer.render_ghost_mesh(

                                partner_obj.mesh, b_model,

                                self.view, self.proj,

                                object_color=_GALLERY_PARTNER_COLOR,

                                alpha=0.35,

                            )

        elif _in_manual_place:

            base_obj = self.scene.get(self._locked_obj_id)

            partner_obj = self.scene.get(self._merge_partner_id)

            if base_obj is not None and partner_obj is not None:

                now = time.perf_counter()

                elapsed = now - self._merge_phase3_entry_time

                pulse = 0.5 + 0.5 * np.sin(elapsed * 5.0)

                for obj in self.scene.objects:

                    if obj.id == self._locked_obj_id:

                        self.renderer.render_mesh(

                            obj.mesh, obj.model_matrix,

                            self.view, self.proj,

                            object_color=_OBJ_COLOR_LOCKED,

                            camera_position=self.camera.position,

                        )

                    elif obj.id == self._merge_partner_id:

                        continue

                    else:

                        self.renderer.render_ghost_mesh(

                            obj.mesh, obj.render_matrix,

                            self.view, self.proj,

                            object_color=obj.color,

                            alpha=0.15,

                        )

                ghost_model = build_model_matrix(

                    self.active_cursor, partner_obj.scale,

                )

                ghost_alpha = 0.4 + 0.2 * pulse

                self.renderer.render_ghost_mesh(

                    partner_obj.mesh, ghost_model,

                    self.view, self.proj,

                    object_color=(1.0, 1.0, 0.4),

                    alpha=ghost_alpha,

                )

        else:

            for obj in self.scene.objects:

                is_sel = (

                    obj.id == self.scene.selected_id

                    or obj.id == self.nearest_id

                    or (self._locked and obj.id == self._locked_obj_id)

                )

                is_focused = (self._focus_active and obj.id == self._focus_obj_id)

                is_background = (self._focus_active and obj.id != self._focus_obj_id)

                if is_background:

                    self.renderer.render_ghost_mesh(

                        obj.mesh, obj.render_matrix, self.view, self.proj,

                        object_color=obj.color,

                        alpha=0.12,

                    )

                    continue

                obj_hl_state: int = 0

                if self._locked and obj.id == self._locked_obj_id:

                    if self.current_state is InteractionState.FOCUS:

                        obj_color = _OBJ_COLOR_FOCUS

                        obj_hl_state = 2

                    elif self.current_state is InteractionState.GRAB:

                        obj_color = _OBJ_COLOR_GRAB

                        obj_hl_state = 2

                    else:

                        obj_color = _OBJ_COLOR_LOCKED

                        obj_hl_state = 2

                elif (

                    in_merge

                    and self._merge_phase == 1

                    and obj.id != self._locked_obj_id

                ):

                    _mp = 0.55 + 0.45 * abs(math.sin(time.perf_counter() * 3.0))

                    if obj.id == self.nearest_id:

                        obj_color = (0.7, 1.0, 0.3)

                        obj_hl_state = 3

                    else:

                        obj_color = (

                            0.05,

                            _MERGE_PARTNER_COLOR[1] * _mp,

                            0.15 * _mp,

                        )

                        obj_hl_state = 1

                elif in_unmerge and self._unmerge_phase == 1 and obj.id == self._locked_obj_id:

                    _n = max(2, self._unmerge_comp_count)

                    _ci = max(1, min(self._unmerge_comp_idx, _n - 1))

                    _comp_color = _UNMERGE_COMP_COLORS[_ci % len(_UNMERGE_COMP_COLORS)]

                    _pulse = 0.65 + 0.35 * abs(math.sin(time.perf_counter() * 3.5))

                    obj_color = tuple(min(1.0, c * _pulse) for c in _comp_color)

                    obj_hl_state = 2

                elif in_unmerge and self._unmerge_phase == 0 and obj.id != self._locked_obj_id:

                    _up = 0.55 + 0.45 * abs(math.sin(time.perf_counter() * 3.0))

                    obj_color = (1.0 * _up, 0.3 * _up, 0.1)

                    obj_hl_state = 1

                elif obj.id == self.nearest_id:

                    obj_color = _OBJ_COLOR_HOVER

                    obj_hl_state = 1

                elif (

                    self.scene.selected_id == obj.id

                    and self.current_state is InteractionState.ROTATE

                ):

                    obj_color = _OBJ_COLOR_TRANSFORM

                    obj_hl_state = 1

                elif is_focused:

                    obj_color = (0.45, 0.75, 1.0)

                    obj_hl_state = 1

                else:

                    obj_color = obj.color

                    obj_hl_state = 0

                _split_el = time.perf_counter() - self._split_feedback_time

                if _split_el < self._SPLIT_FEEDBACK_DURATION:

                    _id_a, _id_b = self._split_feedback_ids

                    if obj.id in (_id_a, _id_b):

                        _st = _split_el / self._SPLIT_FEEDBACK_DURATION

                        _sp = 0.5 + 0.5 * np.sin(_split_el * 8.0)

                        _fade = 1.0 if _st < 0.7 else max(0.0, 1.0 - (_st - 0.7) / 0.3)

                        _glow = 0.3 * _sp * _fade

                        obj_color = (

                            min(1.0, obj_color[0] + _glow),

                            obj_color[1] * (1.0 - 0.3 * _fade),

                            obj_color[2] * (1.0 - 0.3 * _fade),

                        )

                self.renderer.render_mesh(

                    obj.mesh,

                    obj.render_matrix,

                    self.view, self.proj,

                    object_color=obj_color,

                    camera_position=self.camera.position,

                    is_selected=(obj_hl_state >= 2),

                    highlight_state=obj_hl_state,

                )

        if (

            self.tool_manager.app_mode is AppMode.EDIT

            and self.tool_manager.mode is ToolMode.BUILD

        ):

            ghost = self._ghost_meshes.get(self.tool_manager.primitive)

            if ghost is not None:

                ghost_model = build_model_matrix(self.active_cursor, 1.0)

                self.renderer.render_ghost_mesh(

                    ghost, ghost_model, self.view, self.proj,

                    object_color=_GHOST_COLOR,

                    alpha=_GHOST_ALPHA,

                )

        assert self._cursor_mesh is not None

        cursor_model = build_model_matrix(self.active_cursor, self.cursor_scale)

        self.renderer.render_mesh(

            self._cursor_mesh, cursor_model, self.view, self.proj,

            object_color=self.cursor_color,

        )

        if self._banner_frame_bgra is not None:

            self.renderer.draw_overlay(self._banner_frame_bgra)

        self.renderer.end_frame()

        self.profiler.end_render()


    # -----------------------------------------------------------------------

    def run(self) -> None:

        """Execute the main loop until the user quits."""

        self.start()

        try:

            while self._running and not self.renderer.should_close():

                if not self._capture():

                    continue

                self._detect()

                self._classify()

                self._cursor()

                self._select()

                self._state_machine()

                self._fling()

                self._transform()

                self._lerp()

                self._decide_cursor_look()

                self._overlay()

                self._render()

                if not self._keys():

                    break

        finally:

            self.shutdown()


# ---------------------------------------------------------------------------

def main() -> None:

    SystemManager().run()


if __name__ == "__main__":

    main()