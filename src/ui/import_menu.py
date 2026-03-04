"""
Dynamic OBJ file browser with gesture-based navigation.

The import menu allows users to browse and import .obj files from
assets/imports/ using hand gestures:
- Trigger: Left TWO + Right HANGLOOSE
- Navigate: Right FIST (scroll)
- Select: Left PINCH (spawn at origin)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.gestures.classifier import Gesture
from src.utils.importer import Importer


class ImportMenu:
    """Gesture-controlled OBJ file browser overlay.
    
    The menu displays a scrollable list of .obj files from assets/imports/.
    Users can navigate with gestures and select files to import into the scene.
    """
    
    _MENU_WIDTH: int = 320
    _MENU_HEIGHT: int = 400
    _ITEM_HEIGHT: int = 32
    _VISIBLE_ITEMS: int = 10  # Number of items visible at once
    _SCROLL_SPEED: float = 0.15  # Items per frame when scrolling
    def __init__(self, imports_folder: str | Path = "assets/imports") -> None:
        """Initialize the import menu."""
        # 1. First, create the folder attribute so _refresh_file_list can see it
        self._imports_folder = Path(imports_folder)
        self._imports_folder.mkdir(parents=True, exist_ok=True)
        
        # 2. Set up the rest of the attributes
        self._visible: bool = False
        self._scroll_offset: float = 0.0
        self._selected_index: int = 0
        self._files: List[Path] = []
        self._last_scroll_time: float = 0.0
        self._scroll_direction: int = 0 
        self._prev_fist_right: bool = False 
        self._scroll_cooldown: float = 0.2 
        
        # 3. Now it is safe to scan the folder
        self._refresh_file_list()

    def _refresh_file_list(self) -> None:
        """Scan the imports folder for .obj files."""
        # Use self._imports_folder instead of the old name
        self._files = Importer.scan_folder(self._imports_folder)
        if self._selected_index >= len(self._files):
            self._selected_index = max(0, len(self._files) - 1)
        if self._scroll_offset >= len(self._files):
            self._scroll_offset = max(0.0, len(self._files) - self._VISIBLE_ITEMS)

    def close(self) -> None:
        """Explicitly close the menu."""
        self._visible = False
    
    def toggle(self) -> None:
        """Toggle menu visibility."""
        self._visible = not self._visible
        if self._visible:
            self._refresh_file_list()
            self._scroll_offset = 0.0
            self._selected_index = 0
    
    def is_visible(self) -> bool:
        """Check if the menu is currently visible."""
        return self._visible
    
    def update(
        self,
        gesture_left: Gesture,
        gesture_right: Gesture,
        dt: float,
    ) -> Optional[str]:
        """Update menu state based on gestures.
        
        Parameters
        ----------
        gesture_left : Gesture
            Left hand gesture.
        gesture_right : Gesture
            Right hand gesture.
        dt : float
            Time delta since last frame.
        
        Returns
        -------
        Optional[str]
            Filename of selected file if one was chosen, None otherwise.
        """
        if not self._visible:
            return None
        
        # Handle scrolling with right FIST - using rising edge detection with debouncing
        fist_right = (gesture_right == Gesture.FIST)
        current_time = time.perf_counter()
        
        # Rising edge detection: only trigger on transition from non-FIST to FIST
        if fist_right and not self._prev_fist_right:
            # Check cooldown to prevent rapid-fire scrolling
            if current_time - self._last_scroll_time >= self._scroll_cooldown:
                # Increment by one item (not continuous)
                self._scroll_offset += 1.0
                self._last_scroll_time = current_time
                self._scroll_direction = 1
            else:
                self._scroll_direction = 0
        else:
            self._scroll_direction = 0
        
        self._prev_fist_right = fist_right
        
        # Clamp scroll offset
        max_scroll = max(0, len(self._files) - self._VISIBLE_ITEMS)
        self._scroll_offset = max(0.0, min(self._scroll_offset, max_scroll))
        
        # Update selected index based on scroll (ensure it's an integer)
        self._selected_index = int(self._scroll_offset)
        
        # Handle selection with left PINCH
        if gesture_left == Gesture.PINCH:
            if 0 <= self._selected_index < len(self._files):
                selected_file = self._files[self._selected_index]
                self._visible = False  # Close menu after selection
                return selected_file.name
        
        return None
    
    def draw(self, frame: np.ndarray) -> None:
        """Draw the import menu overlay on the frame.
        
        Parameters
        ----------
        frame : np.ndarray
            BGR frame to draw on (modified in-place).
        """
        if not self._visible:
            return
        
        fh, fw = frame.shape[:2]
        
        # Menu position (centered horizontally, top portion)
        menu_x = (fw - self._MENU_WIDTH) // 2
        menu_y = 60
        
        # Ensure menu fits on screen
        if menu_y + self._MENU_HEIGHT > fh:
            menu_y = fh - self._MENU_HEIGHT - 10
        
        # Draw menu background
        menu_roi = frame[menu_y:menu_y + self._MENU_HEIGHT, menu_x:menu_x + self._MENU_WIDTH]
        bg = np.full_like(menu_roi, (30, 30, 40))
        cv2.addWeighted(bg, 0.85, menu_roi, 0.15, 0, dst=menu_roi)
        
        # Draw border
        cv2.rectangle(
            frame,
            (menu_x, menu_y),
            (menu_x + self._MENU_WIDTH - 1, menu_y + self._MENU_HEIGHT - 1),
            (100, 200, 255),  # Cyan border
            2,
            cv2.LINE_AA,
        )
        
        # Draw title
        title = "IMPORT MENU"
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx = menu_x + (self._MENU_WIDTH - tw) // 2
        ty = menu_y + th + 12
        cv2.putText(
            frame, title,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (200, 240, 255), 2, cv2.LINE_AA,
        )
        
        # Draw file list
        start_idx = int(self._scroll_offset)
        end_idx = min(start_idx + self._VISIBLE_ITEMS, len(self._files))
        
        item_y = menu_y + 50
        for i in range(start_idx, end_idx):
            if i >= len(self._files):
                break
            
            file_path = self._files[i]
            filename = file_path.name
            is_selected = (i == self._selected_index)
            
            # Highlight selected item
            if is_selected:
                item_rect = (
                    menu_x + 4,
                    item_y - 20,
                    menu_x + self._MENU_WIDTH - 8,
                    item_y + 2,
                )
                cv2.rectangle(
                    frame,
                    (item_rect[0], item_rect[1]),
                    (item_rect[2], item_rect[3]),
                    (0, 200, 255),  # Electric Cyan highlight
                    2,
                    cv2.LINE_AA,
                )
                bg_rect = frame[item_rect[1]:item_rect[3], item_rect[0]:item_rect[2]]
                highlight_bg = np.full_like(bg_rect, (0, 100, 150))
                cv2.addWeighted(highlight_bg, 0.4, bg_rect, 0.6, 0, dst=bg_rect)
            
            # Truncate filename if too long
            max_chars = 35
            if len(filename) > max_chars:
                filename = filename[:max_chars - 3] + "..."
            
            # Draw filename
            color = (0, 255, 255) if is_selected else (200, 200, 200)  # Cyan for selected, gray for others
            cv2.putText(
                frame, filename,
                (menu_x + 8, item_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                color, 1, cv2.LINE_AA,
            )
            
            item_y += self._ITEM_HEIGHT
        
        # Draw scroll indicator if there are more items
        if len(self._files) > self._VISIBLE_ITEMS:
            scrollbar_x = menu_x + self._MENU_WIDTH - 12
            scrollbar_y = menu_y + 50
            scrollbar_h = self._VISIBLE_ITEMS * self._ITEM_HEIGHT
            
            # Scrollbar background
            cv2.rectangle(
                frame,
                (scrollbar_x, scrollbar_y),
                (scrollbar_x + 6, scrollbar_y + scrollbar_h),
                (60, 60, 70),
                -1,
            )
            
            # Scrollbar thumb
            thumb_pos = int((self._scroll_offset / max(1, len(self._files) - self._VISIBLE_ITEMS)) * scrollbar_h)
            thumb_pos = max(0, min(thumb_pos, scrollbar_h - 20))
            cv2.rectangle(
                frame,
                (scrollbar_x, scrollbar_y + thumb_pos),
                (scrollbar_x + 6, scrollbar_y + thumb_pos + 20),
                (100, 200, 255),
                -1,
            )
        
        # Draw instructions
        if len(self._files) == 0:
            no_files_y = menu_y + self._MENU_HEIGHT // 2
            cv2.putText(
                frame, "No .obj files found",
                (menu_x + 20, no_files_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (150, 150, 150), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame, f"Place files in: {self._imports_folder}",
                (menu_x + 20, no_files_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (120, 120, 120), 1, cv2.LINE_AA,
            )
        else:
            inst_y = menu_y + self._MENU_HEIGHT - 20
            cv2.putText(
                frame, "Right FIST: Scroll | Left PINCH: Select",
                (menu_x + 10, inst_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (150, 200, 255), 1, cv2.LINE_AA,
            )

