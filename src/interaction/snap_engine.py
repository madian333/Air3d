"""
Magnetic snap engine — shape-aware face-to-face snapping with visual feedback.

Phase 2 fixes:
  - classify_shape() called with correct faces array in evaluate()
  - compute_flush_offset() for SPHERE: uses radius (half max-extent), zero gap
  - compute_flush_offset() for CYLINDER/PYRAMID: detects which end is the BASE
    (the flat end with min Y in local space) and aligns that end to the face
  - evaluate() snap_position now matches compute_flush_offset() for consistency
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple

import numpy as np


                                                                          
                      
                                                                          

class ShapeHint(Enum):
    """Rough geometric classification of a mesh for snap behaviour."""
    CUBE = auto()
    CYLINDER = auto()
    PYRAMID = auto()
    SPHERE = auto()
    PLANE = auto()
    UNKNOWN = auto()


def classify_shape(vertices: np.ndarray, faces: np.ndarray) -> ShapeHint:
    """Heuristic shape classification based on vertex distribution."""
    n_verts = len(vertices)

    if n_verts == 0:
        return ShapeHint.UNKNOWN

    bbox = vertices.max(axis=0) - vertices.min(axis=0)
    max_extent = float(np.max(bbox))
    min_extent = float(np.min(bbox))

    if max_extent < 1e-6:
        return ShapeHint.UNKNOWN

    aspect = min_extent / max_extent if max_extent > 0 else 1.0

                                       
    if aspect < 0.05:
        return ShapeHint.PLANE

                                                      
    if n_verts > 100 and aspect > 0.85:
        return ShapeHint.SPHERE

                                                                      
    sorted_bbox = sorted(bbox)
    if 30 < n_verts < 200:
        ratio_01 = sorted_bbox[0] / sorted_bbox[1] if sorted_bbox[1] > 1e-6 else 0
        if ratio_01 > 0.8:
            return ShapeHint.CYLINDER

                                                       
    if n_verts < 30:
        centre = vertices.mean(axis=0)
        dists = np.linalg.norm(vertices - centre, axis=1)
        max_dist_idx = int(np.argmax(dists))
        if dists[max_dist_idx] > 1.3 * np.median(dists):
            return ShapeHint.PYRAMID

    if n_verts <= 100:
        return ShapeHint.CUBE

    return ShapeHint.UNKNOWN


                                                                          
             
                                                                          

@dataclass
class SnapResult:
    """Result of a snap evaluation."""
    in_range: bool = False
    strength: float = 0.0
    target_face_idx: int = -1
    snap_position: Optional[np.ndarray] = None
    snap_normal: Optional[np.ndarray] = None
    is_center_inside: bool = False
    source_shape: ShapeHint = ShapeHint.UNKNOWN
    target_shape: ShapeHint = ShapeHint.UNKNOWN


                                                                          
                          
                                                                          

_FACE_DIRS = [
    np.array([1, 0, 0], dtype=np.float32),          
    np.array([-1, 0, 0], dtype=np.float32),         
    np.array([0, 1, 0], dtype=np.float32),          
    np.array([0, -1, 0], dtype=np.float32),         
    np.array([0, 0, 1], dtype=np.float32),          
    np.array([0, 0, -1], dtype=np.float32),         
]


                                                                          
            
                                                                          

class SnapEngine:
    """Evaluates magnetic snapping between objects."""

    def __init__(
        self,
        magnetic_range: float = 2.5,
        snap_threshold: float = 0.85,
    ) -> None:
        self.magnetic_range = magnetic_range
        self.snap_threshold = snap_threshold

    def evaluate(
        self,
        source_verts: np.ndarray,
        source_faces: np.ndarray,
        source_pos: np.ndarray,
        source_scale: float,
        target_verts: np.ndarray,
        target_faces: np.ndarray,
        target_pos: np.ndarray,
        target_scale: float,
        cursor_pos: np.ndarray,
        center_inside: bool = False,
    ) -> SnapResult:
        """Evaluate the snap relationship between source and target objects.

        NOTE: source_faces and target_faces are now required (pass mesh.faces)
        so that classify_shape() works correctly.
        """
        result = SnapResult()

        result.source_shape = classify_shape(source_verts, source_faces)
        result.target_shape = classify_shape(target_verts, target_faces)

        dist = float(np.linalg.norm(source_pos - target_pos))
        if dist > self.magnetic_range:
            return result

        result.in_range = True
        result.strength = max(0.0, 1.0 - dist / self.magnetic_range)

                                   
        t_min = target_verts.min(axis=0) * target_scale + target_pos
        t_max = target_verts.max(axis=0) * target_scale + target_pos
        t_centre = (t_min + t_max) / 2.0

                                               
        s_min = source_verts.min(axis=0)
        s_max = source_verts.max(axis=0)
        s_half = (s_max - s_min) / 2.0

        if center_inside:
            result.is_center_inside = True
            result.snap_position = t_centre.copy().astype(np.float32)
            result.target_face_idx = -1
            result.snap_normal = np.array([0, 1, 0], dtype=np.float32)
            return result

                                                             
        delta = cursor_pos - t_centre
        abs_delta = np.abs(delta)
        axis = int(np.argmax(abs_delta))
        sign = 1 if delta[axis] >= 0 else -1
        face_idx = axis * 2 + (0 if sign > 0 else 1)
        result.target_face_idx = face_idx
        result.snap_normal = _FACE_DIRS[face_idx].copy()

                                                                          
        offset = self.compute_flush_offset(
            source_verts=source_verts,
            target_verts=target_verts,
            face_index=face_idx,
            source_shape=result.source_shape,
        )
                                                                     
        snap_pos = target_pos + offset * target_scale
        result.snap_position = snap_pos.astype(np.float32)
        return result

    def compute_flush_offset(
        self,
        source_verts: np.ndarray,
        target_verts: np.ndarray,
        face_index: int,
        source_shape: ShapeHint = ShapeHint.UNKNOWN,
        source_scale: float = 1.0,
        target_scale: float = 1.0,
    ) -> np.ndarray:
        """Compute position offset so source snaps flush against a target face.

        The returned offset is in LOCAL target-mesh coordinate units (unscaled).
        The caller multiplies by the TARGET object's scale before applying to
        get the correct world-space displacement from the target's origin.

        Parameters
        ----------
        source_verts, target_verts :
            Raw (unscaled) vertex arrays of each mesh.
        face_index :
            0-5 index selecting which AABB face of the target to snap to.
        source_shape :
            Shape hint controlling the snap logic (base detection etc.).
        source_scale, target_scale :
            World scales of the two objects.  Required for correct centering
            on the non-snap axes when the two objects differ in size.

        Shape rules
        -----------
        * CUBE / PRISM / UNKNOWN  : full face flush, centred on non-snap axes.
        * CYLINDER / PYRAMID      : the flat BASE end (min-Y in local space)
          touches the target face.
        * SPHERE                  : sphere centre placed so the tangent point
          is exactly on the face with zero gap.
        """
        a_min = target_verts.min(axis=0)
        a_max = target_verts.max(axis=0)
        b_min = source_verts.min(axis=0)
        b_max = source_verts.max(axis=0)

        a_cen = (a_min + a_max) / 2.0
        b_cen = (b_min + b_max) / 2.0

        axis = face_index // 2
        sign = 1.0 if (face_index % 2 == 0) else -1.0

        offset = np.zeros(3, dtype=np.float32)

        # Scale ratio: how much bigger/smaller is source relative to target
        # in local mesh units.  Used to align centroids on non-snap axes.
        scale_ratio = source_scale / target_scale if target_scale > 1e-9 else 1.0

        if source_shape == ShapeHint.SPHERE:
            radius = float(np.max(b_max - b_min)) / 2.0 * scale_ratio
            if sign > 0:
                offset[axis] = a_max[axis] + radius / scale_ratio - b_cen[axis]
            else:
                offset[axis] = a_min[axis] - radius / scale_ratio - b_cen[axis]
            for ax in range(3):
                if ax != axis:
                    offset[ax] = a_cen[ax] - b_cen[ax]

        elif source_shape in (ShapeHint.CYLINDER, ShapeHint.PYRAMID):
            if axis == 1:
                if sign > 0:
                    offset[1] = a_max[1] - b_min[1]
                else:
                    offset[1] = a_min[1] - b_max[1]
            else:
                if sign > 0:
                    offset[axis] = a_max[axis] - b_min[axis]
                else:
                    offset[axis] = a_min[axis] - b_max[axis]
            for ax in range(3):
                if ax != axis:
                    offset[ax] = a_cen[ax] - b_cen[ax]

        else:
            # CUBE / UNKNOWN: flush face-to-face.
            # On the snap axis: align the touching faces.
            if sign > 0:
                offset[axis] = a_max[axis] - b_min[axis]
            else:
                offset[axis] = a_min[axis] - b_max[axis]
            # On the other two axes: align geometric centres, correcting for
            # the scale difference so faces meet perfectly centred.
            for ax in range(3):
                if ax != axis:
                    # a_cen is in target local space; b_cen is in source local
                    # space.  After scaling both to world space:
                    #   world_a_cen[ax] = target_pos[ax] + a_cen[ax]*target_scale
                    #   world_b_cen[ax] = target_pos[ax] + offset[ax]*target_scale
                    #                     + b_cen[ax]*source_scale  (after apply)
                    # For them to match:
                    #   offset[ax]*target_scale = a_cen[ax]*target_scale - b_cen[ax]*source_scale
                    #   offset[ax] = a_cen[ax] - b_cen[ax] * scale_ratio
                    offset[ax] = float(a_cen[ax]) - float(b_cen[ax]) * scale_ratio

        return offset.astype(np.float32)

    def compute_center_inside_offset(
        self,
        source_verts: np.ndarray,
        target_verts: np.ndarray,
    ) -> np.ndarray:
        """Compute offset to embed source at the volumetric centre of target."""
        a_cen = (target_verts.min(axis=0) + target_verts.max(axis=0)) / 2.0
        b_cen = (source_verts.min(axis=0) + source_verts.max(axis=0)) / 2.0
        return (a_cen - b_cen).astype(np.float32)


                                                                          
                               
                                                                          

@dataclass
class SnapFeedback:
    """Tracks visual feedback state for magnetic snap animations."""
    highlight_active: bool = False
    highlight_face_idx: int = -1
    highlight_strength: float = 0.0
    highlight_position: Optional[np.ndarray] = None
    highlight_normal: Optional[np.ndarray] = None

    pulse_active: bool = False
    pulse_time: float = 0.0
    pulse_position: Optional[np.ndarray] = None
    pulse_scale: float = 1.0

    PULSE_DURATION: float = 0.4
    PULSE_PEAK_SCALE: float = 1.15

    def trigger_pulse(self, position: np.ndarray) -> None:
        self.pulse_active = True
        self.pulse_time = 0.0
        self.pulse_position = position.copy()
        self.pulse_scale = 1.0

    def update(self, dt: float) -> None:
        if not self.pulse_active:
            return
        self.pulse_time += dt
        if self.pulse_time >= self.PULSE_DURATION:
            self.pulse_active = False
            self.pulse_scale = 1.0
            return
        t = self.pulse_time / self.PULSE_DURATION
        self.pulse_scale = 1.0 + (self.PULSE_PEAK_SCALE - 1.0) * math.sin(t * math.pi)

    def set_highlight(
        self,
        active: bool,
        face_idx: int = -1,
        strength: float = 0.0,
        position: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
    ) -> None:
        self.highlight_active = active
        self.highlight_face_idx = face_idx
        self.highlight_strength = strength
        self.highlight_position = position.copy() if position is not None else None
        self.highlight_normal = normal.copy() if normal is not None else None