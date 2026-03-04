"""
Tool-mode system — maps finger-count gestures to editing modes.

Application modes
-----------------
The system has two **top-level application modes** toggled with **TAB** or
the **FOUR** gesture (all four non-thumb fingers extended, thumb folded):

* **VIEW**  — navigate the scene.  Left PINCH locks an object,
              right TWO rotates it, right hand moves it.
* **EDIT**  — create and modify geometry.  Contains three sub-modes:

Edit-mode sub-tools (two-hand finger-count → mode)
---------------------------------------------------
Both hands must show the same number gesture to switch modes,
preventing accidental flicks from a single hand:

* **Both 1 finger** → ``OBJECT``  — select, grab/move/scale objects.
* **Both 2 fingers** → ``MERGE``  — face-snap merge two objects.
* **Both 3 fingers** → ``BUILD``  — spawn primitives (left PINCH to
  place, right FIST to cycle type).  Selection and resizing are
  disabled in BUILD mode.
* **Both 4 fingers** → toggle VIEW↔EDIT from VIEW mode.

``PINCH`` performs the primary action in every mode, ``OPEN_PALM`` cancels.
``FIST`` is **only** active in BUILD mode where it cycles the primitive type.

Build mode primitive cycling
----------------------------
While ``BUILD`` is active, ``FIST`` cycles the *primitive type* that will
be spawned on the next ``PINCH``:

    Cube → Sphere → Cylinder → Pyramid → Plane → (repeat)

A translucent "ghost" preview of the selected primitive follows the cursor
so the user knows exactly what will be placed.

Example
-------
    from src.interaction.tools import AppMode, ToolMode, ToolManager

    mgr = ToolManager()
    mgr.toggle_app_mode()          # VIEW → EDIT
    mgr.update(Gesture.TWO)        # switches to MERGE mode
    mgr.update(Gesture.PINCH)      # PINCH within MERGE mode
    print(mgr.mode)                # ToolMode.MERGE
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Optional

from src.gestures.classifier import Gesture


                                                                          
                        
                                                                          

class AppMode(Enum):
    """Top-level application mode."""

    VIEW = auto()                           
    EDIT = auto()                                


                                                                          
                                 
                                                                          

class ToolMode(Enum):
    """Editing sub-modes — one active at a time (only relevant in EDIT)."""

    OBJECT = auto()                                            
    MERGE = auto()                                            
    BUILD = auto()                                               
    UNMERGE = auto()                                               


                                                                          
                                  
                                                                          

class PrimitiveType(Enum):
    """Shapes that can be spawned in BUILD mode."""

    CUBE = auto()
    SPHERE = auto()
    CYLINDER = auto()
    PYRAMID = auto()
    PLANE = auto()


_PRIMITIVE_ORDER = list(PrimitiveType)


                                                                          
                                         
                                                                          

_GESTURE_TO_MODE = {
    Gesture.ONE: ToolMode.OBJECT,
    Gesture.TWO: ToolMode.MERGE,
    Gesture.THREE: ToolMode.BUILD,
                                                                                  
}


                                                                          
             
                                                                          

class ToolManager:
    """Tracks the application mode, current tool mode, and build-mode primitive.

    Call :meth:`update` every frame with the latest gesture.  The manager
    only changes state on clear mode-switching gestures — ``PINCH``,
    ``FIST``, and ``OPEN_PALM`` do **not** alter the active mode (they are
    forwarded to the state machine as actions *within* the current mode).

    ``FOUR`` toggles between VIEW and EDIT application modes.

    Parameters
    ----------
    default_mode :
        Initial tool mode at startup.
    """

    def __init__(self, default_mode: ToolMode = ToolMode.OBJECT) -> None:
        self._app_mode: AppMode = AppMode.EDIT                                                      
        self._mode: ToolMode = default_mode
        self._primitive_idx: int = 0                                       
        self._prev_gesture: Gesture = Gesture.NONE

                                                                          
                
                                                                          

    @property
    def app_mode(self) -> AppMode:
        """The top-level application mode (VIEW or EDIT)."""
        return self._app_mode

    @property
    def mode(self) -> ToolMode:
        """The currently active edit sub-mode (only meaningful in EDIT)."""
        return self._mode

    @property
    def primitive(self) -> PrimitiveType:
        """The primitive selected for placement in BUILD mode."""
        return _PRIMITIVE_ORDER[self._primitive_idx]

    def toggle_app_mode(self) -> AppMode:
        """Toggle between VIEW and EDIT.  Returns the new app mode."""
        if self._app_mode is AppMode.VIEW:
            self._app_mode = AppMode.EDIT
        else:
            self._app_mode = AppMode.VIEW
        return self._app_mode

    def set_app_mode(self, mode: AppMode) -> None:
        """Explicitly set the application mode."""
        self._app_mode = mode

    def update(self, gesture_right: Gesture, gesture_left: Gesture = Gesture.NONE) -> bool:
        """Process gestures and return ``True`` if the mode changed.

        Mode switching requires **both hands** to show the same number
        gesture simultaneously, preventing accidental one-hand flicks.

        Mode-switching rules (two-hand)
        --------------------------------
        * Both hands ``FOUR`` in VIEW mode → toggle to EDIT (rising edge).
        * Both hands same number gesture in EDIT → switch sub-mode.
        * ``FIST`` within ``BUILD`` mode → cycle primitive type
          (single hand, rising edge).
        * All other gestures leave the mode unchanged.
        """
        changed: bool = False
        both_agree: bool = (gesture_left == gesture_right)

                                              
                                                   
                                                                     
                                                               
        if (
            both_agree
            and gesture_right is Gesture.FOUR
            and self._prev_gesture is not Gesture.FOUR
        ):
            if self._app_mode is AppMode.VIEW:
                self._app_mode = AppMode.EDIT
                changed = True
            else:
                                                                    
                if self._mode is not ToolMode.UNMERGE:
                    self._mode = ToolMode.UNMERGE
                    changed = True
            self._prev_gesture = gesture_right
            return changed

                                                                            
        if self._app_mode is AppMode.EDIT and both_agree:
            new_mode: Optional[ToolMode] = _GESTURE_TO_MODE.get(gesture_right)
            if new_mode is not None and new_mode != self._mode:
                self._mode = new_mode
                changed = True

                                                                                 
        self._prev_gesture = gesture_right
        return changed

    def cycle_primitive(self, direction: int = 1) -> PrimitiveType:
        """Manually cycle the build primitive.  Returns the new selection."""
        self._primitive_idx = (self._primitive_idx + direction) % len(_PRIMITIVE_ORDER)
        return self.primitive

    def reset(self) -> None:
        """Reset to defaults."""
        self._app_mode = AppMode.EDIT
        self._mode = ToolMode.OBJECT
        self._primitive_idx = 0
        self._prev_gesture = Gesture.NONE

                                                                          
            
                                                                          

    def __repr__(self) -> str:
        return (
            f"ToolManager(app={self._app_mode.name}, mode={self._mode.name}, "
            f"primitive={self.primitive.name})"
        )