"""
Interaction state machine — maps gestures to 3-D scene actions.

States
------
* **HOVER**       — cursor tracks the hand; no object manipulation.
* **GRAB**        — user pinched near an object; object follows the hand delta.
* **ROTATE**      — user showed TWO fingers in VIEW mode; object rotates with palm.
* **VERTEX_EDIT** — user is dragging an individual mesh vertex.
* **BUILD_SPAWN** — about to spawn a primitive at cursor.

Transitions depend on the active **AppMode** and **ToolMode**:

* VIEW mode:  PINCH→GRAB, TWO→ROTATE, OPEN_PALM→HOVER
* EDIT/OBJECT mode: PINCH→GRAB, OPEN_PALM→HOVER
* EDIT/VERTEX mode: PINCH→VERTEX_EDIT
* EDIT/BUILD  mode: PINCH→spawn primitive, FIST→cycle primitive

``FIST`` is **only** active in BUILD mode (cycles primitive type).
In all other contexts FIST is ignored (state stays as-is or returns to HOVER).

The ``Controller`` stores the hand position at the moment a GRAB starts so
that subsequent frames compute a **delta** (offset) rather than snapping
the object to the raw cursor position.

Example
-------
    from src.interaction.state_machine import Controller

    ctrl = Controller(grab_radius=1.2)
    ...
    result = ctrl.update(gesture, cursor_pos, object_pos,
                         selected_vertex_index=idx, v_key_held=True)
    if result.state == InteractionState.VERTEX_EDIT:
        mesh.update_vertex(result.selected_vertex_index, result.vertex_target)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple

import numpy as np

from src.gestures.classifier import Gesture
from src.interaction.tools import AppMode, ToolMode


                                                                          
            
                                                                          

class InteractionState(Enum):
    """Possible interaction modes."""

    HOVER = auto()
    GRAB = auto()
    ROTATE = auto()                                                                      
    FOCUS = auto()                                                                  
    VERTEX_EDIT = auto()
    CREATION = auto()
    BUILD_SPAWN = auto()                                 


                                                                          
               
                                                                          

                                                                  
                                                                  
_VERTEX_Z_SENSITIVITY: float = 0.5


@dataclass(frozen=True, slots=True)
class UpdateResult:
    """Immutable snapshot returned by :meth:`Controller.update`.

    Attributes
    ----------
    state :
        The interaction state *after* this update.
    target_position :
        Suggested world-space position for the manipulated object.
        Only meaningful when ``state == GRAB``; otherwise echoes
        the current object position.
    delta :
        Hand displacement since grab started ``(dx, dy, dz)``.
        Zero when not grabbing.
    selected_vertex_index :
        Index of the vertex being edited, or ``None`` when not in
        ``VERTEX_EDIT``.
    vertex_target :
        Proposed world-space position for the selected vertex
        (depth-locked with 0.5× Z sensitivity).  ``None`` when not
        in ``VERTEX_EDIT``.
    focus_axis :
        Active rotation axis name in FOCUS mode: one of
        ``'horizontal'``, ``'vertical'``, ``'diagonal_a'``,
        ``'diagonal_b'``, or ``None`` when not in FOCUS.
    focus_hand_pos :
        Raw (gl_x, gl_y) of the controlling hand in FOCUS mode,
        used by FocusModeController to compute the slider angle.
        ``None`` when not in FOCUS.
    """

    state: InteractionState
    target_position: np.ndarray                        
    delta: np.ndarray                                   
    selected_vertex_index: Optional[int] = None
    vertex_target: Optional[np.ndarray] = None                 
                                  
    creation_trail: Optional[List[np.ndarray]] = field(default=None)
    creation_dropped_vertices: Optional[List[np.ndarray]] = field(default=None)
    creation_edges: Optional[List[Tuple[int, int]]] = field(default=None)
    creation_just_dropped: bool = False
    creation_snap_index: Optional[int] = None
                          
    build_spawn_requested: bool = False
                               
    focus_axis: Optional[str] = None
    focus_hand_pos: Optional[Tuple[float, float]] = None


                                                                          
            
                                                                          

class Controller:
    """Gesture-driven interaction state machine.

    Parameters
    ----------
    grab_radius :
        Maximum world-space distance between the cursor and the object
        centre for a PINCH to initiate a GRAB.  Objects farther away are
        ignored (the hand stays in HOVER).
    """

    def __init__(
        self,
        grab_radius: float = 1.5,
        pinch_hold_duration: float = 1.0,
        creation_snap_radius: float = 0.15,
    ) -> None:
        self._grab_radius: float = grab_radius
        self._pinch_hold_duration: float = pinch_hold_duration
        self._creation_snap_radius: float = creation_snap_radius

        self._state: InteractionState = InteractionState.HOVER

                                              
        self._initial_hand_pos: Optional[np.ndarray] = None         
        self._initial_obj_pos: Optional[np.ndarray] = None          

                                 
        self._vertex_index: Optional[int] = None
        self._vertex_initial_pos: Optional[np.ndarray] = None        
        self._vertex_hand_origin: Optional[np.ndarray] = None        

                                                            
        self._pinch_start_time: Optional[float] = None

                                   
        self._creation_trail: List[np.ndarray] = []
        self._creation_verts: List[np.ndarray] = []                        
        self._creation_edges: List[Tuple[int, int]] = []                                        
        self._creation_just_dropped: bool = False
        self._creation_snap_index: Optional[int] = None
        self._prev_gesture: Gesture = Gesture.NONE                                 

                                
        self._build_spawn_requested: bool = False

                                
        self._focus_axis: str = 'horizontal'                        
        self._focus_has_object: bool = False                                   
                          
        self._focus_axis_cycle: List[str] = [
            'horizontal', 'vertical', 'diagonal_a', 'diagonal_b'
        ]
        self._prev_one_in_focus: bool = False                            
        self._focus_exit_armed: bool = False                                     
        self._prev_left_fist_in_focus: bool = False                                    

                                                                          
                
                                                                          

    @property
    def state(self) -> InteractionState:
        """Current interaction state (read-only)."""
        return self._state

    @property
    def focus_active(self) -> bool:
        """True when the controller is currently in FOCUS mode."""
        return self._state is InteractionState.FOCUS

    @property
    def focus_axis(self) -> str:
        """Current rotation axis key in FOCUS mode."""
        return self._focus_axis

    def update(
        self,
        gesture: Gesture,
        cursor_pos: Tuple[float, float, float] | np.ndarray,
        object_pos: Tuple[float, float, float] | np.ndarray,
        *,
        app_mode: AppMode = AppMode.VIEW,
        tool_mode: ToolMode = ToolMode.OBJECT,
        selected_vertex_index: Optional[int] = None,
        selected_vertex_pos: Optional[np.ndarray] = None,
        v_key_held: bool = False,
                                                              
        left_gesture: Optional[Gesture] = None,
    ) -> UpdateResult:
        """Advance the state machine by one frame.

        Parameters
        ----------
        gesture :
            The temporally-smoothed gesture from ``GestureClassifier``.
        cursor_pos :
            Current 3-D world-space position of the hand cursor.
        object_pos :
            Current 3-D world-space position of the manipulated object.
        app_mode :
            Top-level application mode (VIEW or EDIT).
        tool_mode :
            Active tool mode from ``ToolManager`` (only used in EDIT mode).
        selected_vertex_index :
            Index of the vertex currently under the ray.
        selected_vertex_pos :
            World-space position of that vertex.
        v_key_held :
            ``True`` when the **V** key is currently pressed.

        Returns
        -------
        UpdateResult
        """
        cursor: np.ndarray = np.asarray(cursor_pos, dtype=np.float32)
        obj: np.ndarray = np.asarray(object_pos, dtype=np.float32)

        now: float = time.monotonic()

                                                                          
        if gesture is Gesture.NONE:
            self._pinch_start_time = None
            self._prev_gesture = gesture
            return self._make_result(cursor, obj)

                                                                          
        if self._state is InteractionState.VERTEX_EDIT:
            if gesture is Gesture.PINCH:
                                                            
                return self._make_result(cursor, obj)
                                      
            self._exit_vertex_edit()
            self._pinch_start_time = None
            if gesture in (Gesture.OPEN_PALM, Gesture.FIST):
                self._exit_grab()
                self._state = InteractionState.HOVER
            self._prev_gesture = gesture
            return self._make_result(cursor, obj)

                                                                          
                               
                                                                          
        if app_mode is AppMode.VIEW:

                                                                          
                                                                        
                                                           
                                                                          
            if self._state is InteractionState.FOCUS:

                                                                        
                both_two = (gesture is Gesture.TWO and left_gesture is Gesture.TWO)
                if both_two:
                    if not self._focus_exit_armed:
                        self._focus_exit_armed = True
                else:
                    if self._focus_exit_armed:
                                                         
                        self._exit_focus()
                        self._focus_exit_armed = False
                        self._prev_gesture = gesture
                        return self._make_result(cursor, obj)
                                                         
                    self._focus_exit_armed = False

                                                                    
                if left_gesture is Gesture.FIST and not self._prev_left_fist_in_focus:
                    idx = self._focus_axis_cycle.index(self._focus_axis)
                    self._focus_axis = self._focus_axis_cycle[
                        (idx + 1) % len(self._focus_axis_cycle)
                    ]
                self._prev_left_fist_in_focus = (left_gesture is Gesture.FIST)

                                                                           
                                                                          
                                                                              
                                                                      
                self._prev_gesture = gesture
                return self._make_result(cursor, obj)

                                                                          
                                                                      
                                                                          
            if gesture is Gesture.OPEN_PALM:
                self._exit_grab()
                self._exit_vertex_edit()
                self._build_spawn_requested = False
                self._pinch_start_time = None
                self._state = InteractionState.HOVER

            elif gesture is Gesture.PINCH:
                if self._state is InteractionState.GRAB:
                    pass                
                else:
                    dist: float = float(np.linalg.norm(cursor - obj))
                    if dist <= self._grab_radius:
                        self._state = InteractionState.GRAB
                        self._initial_hand_pos = cursor.copy()
                        self._initial_obj_pos = obj.copy()

            elif gesture is Gesture.TWO:
                                                                   
                self._exit_grab()
                self._focus_axis = 'horizontal'
                self._focus_has_object = True
                self._focus_exit_armed = False
                self._prev_left_fist_in_focus = False
                self._state = InteractionState.FOCUS

            elif gesture is Gesture.FIST:
                pass                                                    

            else:
                if self._state not in (
                    InteractionState.GRAB,
                    InteractionState.ROTATE,
                ):
                    self._exit_grab()
                    self._state = InteractionState.HOVER

            self._prev_gesture = gesture
            return self._make_result(cursor, obj)

                                                                          
                               
                                                                          
        if gesture is Gesture.OPEN_PALM:
            self._exit_grab()
            self._exit_vertex_edit()
            self._build_spawn_requested = False
            self._pinch_start_time = None
            self._state = InteractionState.HOVER

        elif gesture is Gesture.FIST:
                                                                       
                                                                     
            if tool_mode is not ToolMode.BUILD:
                pass                                   
                                                                                

        elif gesture is Gesture.PINCH:
                                                       

            if tool_mode is ToolMode.OBJECT:
                                                                 
                if self._state is InteractionState.GRAB:
                    pass                
                else:
                    has_vertex: bool = (
                        selected_vertex_index is not None
                        and selected_vertex_pos is not None
                    )
                    if self._pinch_start_time is None:
                        self._pinch_start_time = now
                    pinch_elapsed: float = now - self._pinch_start_time
                    if has_vertex and (
                        v_key_held
                        or pinch_elapsed >= self._pinch_hold_duration
                    ):
                        self._state = InteractionState.VERTEX_EDIT
                        vp = np.asarray(selected_vertex_pos, dtype=np.float32)
                        self._vertex_index = selected_vertex_index
                        self._vertex_initial_pos = vp.copy()
                        self._vertex_hand_origin = cursor.copy()
                        self._exit_grab()
                    else:
                        dist = float(np.linalg.norm(cursor - obj))
                        if dist <= self._grab_radius:
                            self._state = InteractionState.GRAB
                            self._initial_hand_pos = cursor.copy()
                            self._initial_obj_pos = obj.copy()

            elif tool_mode is ToolMode.VERTEX:
                                                                
                if self._state is InteractionState.VERTEX_EDIT:
                    pass                
                elif (
                    selected_vertex_index is not None
                    and selected_vertex_pos is not None
                ):
                    self._state = InteractionState.VERTEX_EDIT
                    vp = np.asarray(selected_vertex_pos, dtype=np.float32)
                    self._vertex_index = selected_vertex_index
                    self._vertex_initial_pos = vp.copy()
                    self._vertex_hand_origin = cursor.copy()
                    self._exit_grab()

            elif tool_mode is ToolMode.BUILD:
                                                                    
                if self._prev_gesture is not Gesture.PINCH:
                    self._build_spawn_requested = True
                    self._state = InteractionState.BUILD_SPAWN
                else:
                    self._build_spawn_requested = False

            else:
                                                     
                if self._state is not InteractionState.GRAB:
                    dist = float(np.linalg.norm(cursor - obj))
                    if dist <= self._grab_radius:
                        self._state = InteractionState.GRAB
                        self._initial_hand_pos = cursor.copy()
                        self._initial_obj_pos = obj.copy()

        self._prev_gesture = gesture
        return self._make_result(cursor, obj)

    def reset(self) -> None:
        """Force the controller back to HOVER and clear all state memory."""
        self._exit_grab()
        self._exit_vertex_edit()
        self._exit_focus()
        self._build_spawn_requested = False
        self._pinch_start_time = None
        self._prev_gesture = Gesture.NONE
        self._focus_exit_armed = False
        self._prev_left_fist_in_focus = False
        self._state = InteractionState.HOVER

                                                                          
                      
                                                                          

    def _make_result(
        self,
        cursor: np.ndarray,
        obj: np.ndarray,
    ) -> UpdateResult:
        """Build an ``UpdateResult`` for the current state."""
                                                                          
        if (
            self._state is InteractionState.GRAB
            and self._initial_hand_pos is not None
            and self._initial_obj_pos is not None
        ):
            delta: np.ndarray = cursor - self._initial_hand_pos
            target: np.ndarray = self._initial_obj_pos + delta
            return UpdateResult(
                state=self._state,
                target_position=target,
                delta=delta,
            )

                                                                          
        if (
            self._state is InteractionState.VERTEX_EDIT
            and self._vertex_hand_origin is not None
            and self._vertex_initial_pos is not None
            and self._vertex_index is not None
        ):
            raw_delta: np.ndarray = cursor - self._vertex_hand_origin
                                                                  
                                                                        
            scaled_delta: np.ndarray = raw_delta.copy()
            scaled_delta[2] *= _VERTEX_Z_SENSITIVITY
            vtx_target: np.ndarray = self._vertex_initial_pos + scaled_delta
            return UpdateResult(
                state=self._state,
                target_position=obj,
                delta=raw_delta,
                selected_vertex_index=self._vertex_index,
                vertex_target=vtx_target,
            )

                                                                          
        if self._state is InteractionState.CREATION:
            return UpdateResult(
                state=self._state,
                target_position=obj,
                delta=np.zeros(3, dtype=np.float32),
                creation_trail=list(self._creation_trail),
                creation_dropped_vertices=list(self._creation_verts),
                creation_edges=list(self._creation_edges),
                creation_just_dropped=self._creation_just_dropped,
                creation_snap_index=self._creation_snap_index,
            )

                                                                           
        if self._state is InteractionState.BUILD_SPAWN:
            return UpdateResult(
                state=self._state,
                target_position=obj,
                delta=np.zeros(3, dtype=np.float32),
                build_spawn_requested=self._build_spawn_requested,
            )

                                                                           
        if self._state is InteractionState.ROTATE:
            return UpdateResult(
                state=self._state,
                target_position=obj,
                delta=np.zeros(3, dtype=np.float32),
            )

                                                                           
        if self._state is InteractionState.FOCUS:
            hand_2d: Optional[Tuple[float, float]] = (
                (float(cursor[0]), float(cursor[1])) if cursor is not None else None
            )
            return UpdateResult(
                state=self._state,
                target_position=obj,                                           
                delta=np.zeros(3, dtype=np.float32),
                focus_axis=self._focus_axis,
                focus_hand_pos=hand_2d,
            )

        return UpdateResult(
            state=self._state,
            target_position=obj,
            delta=np.zeros(3, dtype=np.float32),
        )

    def _exit_focus(self) -> None:
        """Clear focus-mode state when leaving FOCUS."""
        self._focus_has_object = False
        self._prev_one_in_focus = False
        self._focus_exit_armed = False
        self._prev_left_fist_in_focus = False
        if self._state is InteractionState.FOCUS:
            self._state = InteractionState.HOVER

    def _exit_grab(self) -> None:
        """Clear grab-specific memory when leaving GRAB state."""
        self._initial_hand_pos = None
        self._initial_obj_pos = None

    def _exit_vertex_edit(self) -> None:
        """Clear vertex-edit memory when leaving VERTEX_EDIT state."""
        self._vertex_index = None
        self._vertex_initial_pos = None
        self._vertex_hand_origin = None

    def _exit_creation(self) -> None:
        """Clear creation-mode memory when leaving CREATION state."""
        self._creation_trail = []
        self._creation_verts = []
        self._creation_edges = []
        self._creation_just_dropped = False
        self._creation_snap_index = None

    def _find_creation_snap(
        self,
        cursor: np.ndarray,
    ) -> Optional[int]:
        """Return the index of a dropped creation vertex near *cursor*, or None."""
        for i, v in enumerate(self._creation_verts):
            if float(np.linalg.norm(cursor - v)) <= self._creation_snap_radius:
                return i
        return None

                                                                          
                    
                                                                          

    def __repr__(self) -> str:
        grabbing: str = (
            "yes" if self._initial_hand_pos is not None else "no"
        )
        editing: str = (
            f"v{self._vertex_index}" if self._vertex_index is not None else "no"
        )
        creating: str = (
            f"{len(self._creation_verts)}v" if self._state is InteractionState.CREATION else "no"
        )
        return (
            f"Controller(state={self._state.name}, "
            f"grab_active={grabbing}, vertex_edit={editing}, "
            f"creation={creating}, radius={self._grab_radius})"
        )