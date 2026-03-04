"""
Interaction Manager - Fixed Merge Options & Targets.

Phase 2 fixes:
  - get_merge_targets(): uses actual mesh AABB extents, not hardcoded 0.5
  - merge_objects_at_face(): shape-aware zero-gap snapping via SnapEngine
  - merge_objects(): records MergeComponent data for undo/unmerge
  - unmerge_object(): fully implemented using stored component data
"""
from __future__ import annotations
import copy
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any


@dataclass
class MergeTarget:
    component_idx: int
    face_idx: int
    position: np.ndarray
    is_group: bool = False
    is_manual: bool = False


@dataclass
class MergeComponent:
    """Records one 'layer' of a merged object so it can be split back out.

    ``vert_start`` / ``vert_end``  — slice of the combined mesh's vertex array
    that belongs to this component.
    ``face_start`` / ``face_end``  — slice of the combined mesh's face array.
    ``local_offset``               — world-space position offset relative to the
    parent object's position at merge time (used to reconstruct position on split).
    ``original_color``             — color of the original standalone object.
    ``original_scale``             — scale of the original standalone object.
    """
    vert_start: int
    vert_end: int
    face_start: int
    face_end: int
    local_offset: np.ndarray                              
    original_color: Tuple
    original_scale: float = 1.0


class SceneObject:
    """A single object in the scene with position, rotation, scale and mesh."""

    def __init__(self, uid: int, mesh_data: Any, pos: np.ndarray, clr: Tuple):
        from src.interaction.transform_controller import build_model_matrix
        self._build_model_matrix = build_model_matrix

        self.id = uid
        self.mesh = mesh_data
        self.color = clr
        self.position = pos.astype(np.float32)
        self.display_position = pos.astype(np.float32)
                                                                           
        self.rotation = np.eye(4, dtype=np.float32)
        self.scale = 1.0
        self.merge_components: List[MergeComponent] = []

                                                                      
                                                            
                                                                       
        self._focus_matrix: Optional[np.ndarray] = None

    @property
    def model_matrix(self) -> np.ndarray:
        """Compose the 4×4 model matrix from position, scale, and rotation."""
        return self._build_model_matrix(self.position, self.scale, self.rotation)

    @property
    def render_matrix(self) -> np.ndarray:
        """The matrix to use for rendering — focus override if active."""
        fm = getattr(self, '_focus_matrix', None)
        if fm is not None:
            return fm
        return self.model_matrix


class Scene:
    def __init__(self):
        self.objects: List[SceneObject] = []
        self._next_id = 1
        self.selected_id: Optional[int] = None
        self._undo_stack: List[List[Any]] = []
        self._redo_stack: List[List[Any]] = []

    def __len__(self): return len(self.objects)

    def get(self, obj_id: int) -> Optional[SceneObject]:
        return next((o for o in self.objects if o.id == obj_id), None)

    @property
    def selected_object(self) -> Optional[SceneObject]:
        return self.get(self.selected_id)

    def add_object(self, mesh: Any, position: np.ndarray,
                   color: Tuple[float, float, float]) -> int:
        obj = SceneObject(self._next_id, mesh, position, color)
        self.objects.append(obj)
        self._save_state()
        self._next_id += 1
        return obj.id

    def remove_object(self, obj_id: int):
        self.objects = [o for o in self.objects if o.id != obj_id]
        if self.selected_id == obj_id:
            self.selected_id = None
        self._save_state()

    def find_nearest_object(self, cursor_pos: np.ndarray,
                            max_distance: float) -> Optional[int]:
        """Return the ID of the nearest scene object to *cursor_pos*.

        Selection uses an XY-dominant distance metric: full weight on X/Y but
        only 0.25× weight on Z.  This compensates for the palm-scale depth
        proxy being noisier than lateral hand position, which previously made
        objects difficult to select when the cursor Z didn't perfectly match
        the object's Z.
        """
        best_id, min_dist = None, max_distance
        for o in self.objects:
            diff = o.display_position - cursor_pos
            # Down-weight depth (Z) so lateral position dominates selection.
            weighted = np.array([diff[0], diff[1], diff[2] * 0.25], dtype=np.float32)
            d = float(np.linalg.norm(weighted))
            if d < min_dist:
                min_dist, best_id = d, o.id
        return best_id

                                                                          
                                     
                                                                          

    def get_merge_targets(self, obj_id: int) -> List[MergeTarget]:
        """Return 6 MergeTargets for the 6 LOCAL faces of the object.

        face_idx 0-5 maps to +X,-X,+Y,-Y,+Z,-Z in the object's OWN local space.
        The world position stored in each MergeTarget is the face centre in world
        space (used for cursor-proximity highlighting in the gallery), computed
        as: pos + rot3 @ (face_local_pt * scale).
        """
        obj = self.get(obj_id)
        if not obj:
            return []

        LOCAL_NORMALS = np.array([
            [1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]
        ], dtype=np.float32)

        rot3 = obj.rotation[:3, :3]
        verts = obj.mesh.vertices
        v_cen = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
        v_half = (verts.max(axis=0) - verts.min(axis=0)) / 2.0

        targets = []
        for f_idx in range(6):
            # Local face centre = mesh AABB centre + half-extent in face direction
            snap_local = v_cen + LOCAL_NORMALS[f_idx] * v_half
            # World position of this face centre
            world_pt = (obj.position + rot3 @ (snap_local * obj.scale)).astype(np.float32)
            targets.append(MergeTarget(
                component_idx=-1,
                face_idx=f_idx,
                position=world_pt,
                is_group=False,
            ))
        return targets
    def merge_objects(self, id_a: int, id_b: int,
                      rel_transform: Optional[np.ndarray] = None,
                      local_offset_override: Optional[np.ndarray] = None,
                      ) -> Optional[int]:
        """Combine B into A, recording component data for future unmerge.

        Parameters
        ----------
        rel_transform : np.ndarray or None
            Pre-computed 4x4 matrix expressing B's vertices in A's local
            frame.  When *None* (legacy path) it is derived from
            ``inv(A.model) @ B.model``.
        local_offset_override : np.ndarray or None
            When supplied, used as the ``local_offset`` stored on the
            ``MergeComponent`` (for later unmerge).  If *None*, falls back
            to ``obj_b.position - obj_a.position``.
        """
        obj_a, obj_b = self.get(id_a), self.get(id_b)
        if not obj_a or not obj_b:
            return None

        if rel_transform is None:
            try:
                rel_transform = np.linalg.inv(obj_a.model_matrix) @ obj_b.model_matrix
            except np.linalg.LinAlgError:
                return None

                                                            
        n_verts_before = len(obj_a.mesh.vertices)
        n_faces_before = len(obj_a.mesh.faces)
        n_verts_b = len(obj_b.mesh.vertices)
        n_faces_b = len(obj_b.mesh.faces)

                                                      
        if not obj_a.merge_components:
            obj_a.merge_components.append(MergeComponent(
                vert_start=0,
                vert_end=n_verts_before,
                face_start=0,
                face_end=n_faces_before,
                local_offset=np.zeros(3, dtype=np.float32),
                original_color=obj_a.color,
                original_scale=obj_a.scale,
            ))

                                 
        if local_offset_override is not None:
            local_offset = np.asarray(local_offset_override, dtype=np.float32)
        else:
            local_offset = (obj_b.position - obj_a.position).astype(np.float32)
        obj_a.merge_components.append(MergeComponent(
            vert_start=n_verts_before,
            vert_end=n_verts_before + n_verts_b,
            face_start=n_faces_before,
            face_end=n_faces_before + n_faces_b,
            local_offset=local_offset,
            original_color=obj_b.color,
            original_scale=obj_b.scale,
        ))

                                         
        if hasattr(obj_a.mesh, 'combine'):
            new_mesh = obj_a.mesh.combine(obj_b.mesh, rel_transform)
            new_mesh.upload()
            obj_a.mesh.release()
            obj_a.mesh = new_mesh

        self.remove_object(id_b)
        
        # Clamp merged object position to stay within scene bounds
        self._clamp_object_to_bounds(id_a)
        
        return id_a
    
    def _clamp_object_to_bounds(self, obj_id: int) -> None:
        """Clamp an object's position to ensure it stays within visible scene bounds.
        
        Uses the same "soft bounce" strategy as split containment to keep
        objects fully visible and reachable.
        
        Parameters
        ----------
        obj_id : int
            ID of the object to clamp.
        """
        obj = self.get(obj_id)
        if obj is None:
            return
        
        # World bounds (matching SystemManager constants)
        WB_X = 4.2
        WB_Y = 2.8
        WB_Z_MIN = -1.2
        WB_Z_MAX = 3.2
        
        p = obj.position.copy()
        
        # Calculate mesh bounding sphere radius
        mesh_radius: float = 0.0
        if obj.mesh is not None:
            try:
                verts = np.asarray(obj.mesh.vertices)
                if verts.size > 0:
                    mesh_radius = float(np.max(np.linalg.norm(verts, axis=1))) * abs(obj.scale)
            except Exception:
                pass
        
        r = mesh_radius
        
        # Tighten bounds by mesh radius
        wb_x = max(0.0, WB_X - r)
        wb_y = max(0.0, WB_Y - r)
        wb_z_max = WB_Z_MAX - r
        wb_z_min = WB_Z_MIN + r
        if wb_z_min > wb_z_max:
            wb_z_min = (WB_Z_MIN + WB_Z_MAX) / 2
            wb_z_max = wb_z_min
        
        # Soft bounce: reflect from nearest wall
        if p[0] > wb_x:
            p[0] = wb_x - (p[0] - wb_x)
        elif p[0] < -wb_x:
            p[0] = -wb_x + (-wb_x - p[0])
        
        if p[1] > wb_y:
            p[1] = wb_y - (p[1] - wb_y)
        elif p[1] < -wb_y:
            p[1] = -wb_y + (-wb_y - p[1])
        
        if p[2] > wb_z_max:
            p[2] = wb_z_max - (p[2] - wb_z_max)
        elif p[2] < wb_z_min:
            p[2] = wb_z_min + (wb_z_min - p[2])
        
        # Update object position
        obj.position = p.astype(np.float32)
        obj.display_position = p.astype(np.float32)

    def merge_objects_at_face(self, id_a, id_b, face_idx,
                              target_component,
                              b_offset=None) -> Optional[int]:
        """Snap B flush against one of A's local faces, then merge.

        face_idx 0-5 = A's local faces: +X,-X,+Y,-Y,+Z,-Z.

        Parameters
        ----------
        b_offset : np.ndarray or None
            The local-space offset computed by the gallery preview.  When
            provided the merge reproduces exactly the same geometry the user
            saw in the preview — no rotation-aware recalculation is needed.

        Algorithm (when *b_offset* is supplied):
        1. Set B's rotation and scale to match A so that
           ``rel_transform = inv(A.model) @ B.model`` becomes a pure
           translation by *b_offset*.
        2. Compute B's world position as
           ``A.position + rot3_a @ (b_offset * A.scale)``.
        This guarantees the merged result is pixel-identical to the gallery
        preview.
        """
        obj_a, obj_b = self.get(id_a), self.get(id_b)
        if not obj_a or not obj_b:
            return None

        if b_offset is not None:
            # ---- Gallery-consistent path ------------------------------------
            # The gallery preview renders B's verts at (local_vert + b_offset)
            # alongside A's verts, both under a uniform preview transform.
            # After merge, A's combined mesh is rendered via A.model_matrix.
            # So we need  rel_transform = T(b_offset)  — a pure translation
            # in A's local frame — which makes mesh.combine() place B's local
            # verts at exactly (vert + b_offset), pixel-identical to the
            # gallery preview.  No world-space round-trip, no inv(), no
            # precision loss.
            b_off = np.asarray(b_offset, dtype=np.float32)
            rel = np.eye(4, dtype=np.float32)
            rel[0, 3] = b_off[0]
            rel[1, 3] = b_off[1]
            rel[2, 3] = b_off[2]

            # local_offset for MergeComponent (used by unmerge) — world-space
            # displacement between the two object origins.  Since rel is just
            # T(b_offset) in A's local frame, the world equivalent is
            # rot3_a @ (b_offset * scale_a).
            rot3_a = obj_a.rotation[:3, :3]
            world_offset = (rot3_a @ (b_off * obj_a.scale)).astype(np.float32)

            return self.merge_objects(id_a, id_b,
                                     rel_transform=rel,
                                     local_offset_override=world_offset)
        else:
            # ---- Legacy / fallback path (no gallery offset available) --------
            LOCAL_NORMALS = np.array([
                [1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]
            ], dtype=np.float32)

            rot3_a = obj_a.rotation[:3, :3]
            rot3_b = obj_b.rotation[:3, :3]

            if (
                target_component is not None
                and target_component >= 0
                and target_component < len(obj_a.merge_components)
            ):
                comp = obj_a.merge_components[target_component]
                verts_a = obj_a.mesh.vertices[comp.vert_start:comp.vert_end]
            else:
                verts_a = obj_a.mesh.vertices

            a_cen = (verts_a.min(axis=0) + verts_a.max(axis=0)) / 2.0
            a_half = (verts_a.max(axis=0) - verts_a.min(axis=0)) / 2.0
            snap_local = a_cen + LOCAL_NORMALS[face_idx] * a_half
            c_a_world = obj_a.position + rot3_a @ (snap_local * obj_a.scale)

            n_a_world = rot3_a @ LOCAL_NORMALS[face_idx]
            b_normals_world = (rot3_b @ LOCAL_NORMALS.T).T
            dots = b_normals_world @ n_a_world
            opposing = int(np.argmin(dots))

            verts_b = obj_b.mesh.vertices
            b_cen = (verts_b.min(axis=0) + verts_b.max(axis=0)) / 2.0
            b_half = (verts_b.max(axis=0) - verts_b.min(axis=0)) / 2.0
            b_opp_local = b_cen + LOCAL_NORMALS[opposing] * b_half

            new_b_pos = (c_a_world - rot3_b @ (b_opp_local * obj_b.scale)).astype(np.float32)
            obj_b.position = new_b_pos
            obj_b.display_position = new_b_pos.copy()

            return self.merge_objects(id_a, id_b)
    def merge_objects_at_position(self, id_a, id_b, pos) -> Optional[int]:
        obj_b = self.get(id_b)
        if obj_b:
            obj_b.position = np.asarray(pos, dtype=np.float32)
        return self.merge_objects(id_a, id_b)

    def unmerge_object(self, obj_id: int) -> Optional[Tuple[int, int]]:
        """Split the last-merged component back out as a new standalone object.

        Returns ``(original_id, new_id)`` on success, ``None`` if the object
        has no recorded merge history.
        """
        obj = self.get(obj_id)
        if not obj or len(obj.merge_components) < 2:
            return None
                                                                       
        return self.unmerge_object_component(obj_id, len(obj.merge_components) - 1)

    def unmerge_object_component(self, obj_id: int, comp_idx: int) -> Optional[Tuple[int, int]]:
        """Split a specific component out of a merged object by index.

        ``comp_idx`` is an index into ``obj.merge_components`` (0 = the base
        object itself; 1..N are the merged-in pieces).  Index 0 cannot be
        split this way (it IS the base object).

        Returns ``(original_id, new_id)`` on success, ``None`` on failure.
        """
        obj = self.get(obj_id)
        if not obj or len(obj.merge_components) < 2:
            return None
        if comp_idx <= 0 or comp_idx >= len(obj.merge_components):
            return None

        comp = obj.merge_components.pop(comp_idx)

                                                                     
        all_verts = obj.mesh.vertices
        all_faces = obj.mesh.faces
        all_norms = obj.mesh.normals

        b_verts = all_verts[comp.vert_start:comp.vert_end].copy()
        b_norms = (all_norms[comp.vert_start:comp.vert_end].copy()
                   if len(all_norms) else np.zeros_like(b_verts))
        b_faces_raw = all_faces[comp.face_start:comp.face_end].copy()
        b_faces = b_faces_raw - comp.vert_start                       

                                                                               
        a_verts = np.concatenate([
            all_verts[:comp.vert_start],
            all_verts[comp.vert_end:],
        ], axis=0)
        a_norms_parts = []
        if len(all_norms):
            a_norms_parts = [all_norms[:comp.vert_start], all_norms[comp.vert_end:]]
            a_norms = np.concatenate(a_norms_parts, axis=0)
        else:
            a_norms = np.zeros_like(a_verts)

                                                                              
                                                            
        n_removed = comp.vert_end - comp.vert_start
        a_faces_before = all_faces[:comp.face_start].copy()
        a_faces_after  = all_faces[comp.face_end:].copy()
                                                                              
        a_faces_after = np.where(a_faces_after >= comp.vert_end,
                                 a_faces_after - n_removed,
                                 a_faces_after)
        a_faces = np.concatenate([a_faces_before, a_faces_after], axis=0)

                                                                            
                                                                           
        n_faces_removed = comp.face_end - comp.face_start
        for i, c in enumerate(obj.merge_components):
            if c.vert_start >= comp.vert_end:
                c.vert_start -= n_removed
                c.vert_end   -= n_removed
            if c.face_start >= comp.face_end:
                c.face_start -= n_faces_removed
                c.face_end   -= n_faces_removed

                                                                              
        if len(obj.merge_components) == 1:
            obj.merge_components.clear()

                                           
        from src.geometry.mesh import Mesh
        new_mesh_a = Mesh(a_verts, a_faces, a_norms)
        new_mesh_a.upload()
        obj.mesh.release()
        obj.mesh = new_mesh_a

                                                                 
        b_world_pos = obj.position + comp.local_offset

                                                      
        new_mesh_b = Mesh(b_verts, b_faces, b_norms)
        new_mesh_b.upload()
        new_id = self._next_id
        self._next_id += 1
        new_obj = SceneObject(new_id, new_mesh_b, b_world_pos, comp.original_color)
        new_obj.scale = comp.original_scale
        new_obj.rotation = obj.rotation.copy()
        self.objects.append(new_obj)

        self._save_state()
        return obj_id, new_id

    def duplicate_object(self, obj_id: int) -> Optional[int]:
        orig = self.get(obj_id)
        if not orig:
            return None
        new_id = self.add_object(
            orig.mesh,
            orig.position + np.array([0.5, 0.5, 0.5], dtype=np.float32),
            orig.color,
        )
        new_obj = self.get(new_id)
        if new_obj:
            new_obj.rotation = orig.rotation.copy()
            new_obj.scale = orig.scale
        return new_id

    def check_fling(self, obj_id, velocity):
        if obj_id and velocity > 12.0:
            self.remove_object(obj_id)
            return True
        return False

    def total_geometry(self):
        return sum(o.mesh.count for o in self.objects), 0

    def _save_state(self):
        self._undo_stack.append([copy.deepcopy(o) for o in self.objects])
        if len(self._undo_stack) > 20:
            self._undo_stack.pop(0)

    def _reupload_meshes(self) -> None:
        """Re-upload all mesh GPU data after an undo/redo restore.

        deepcopy preserves the Python-level VAO/VBO integer handles, but those
        OpenGL objects are destroyed by later operations.  We MUST zero out
        the handles so upload() allocates fresh buffers rather than trying to
        fill destroyed ones.
        """
        for obj in self.objects:
            try:
                # Reset stale handles from the deepcopy so upload()
                # allocates new GPU buffers unconditionally.
                obj.mesh.vao = 0
                obj.mesh._vbo = 0
                obj.mesh._ebo = 0
                obj.mesh.upload()
            except Exception as exc:
                print(f"[Scene] Mesh re-upload failed for obj {obj.id}: {exc}")

    def undo(self):
        if len(self._undo_stack) < 2:
            return False
        self._redo_stack.append(self._undo_stack.pop())
        self.objects = self._undo_stack[-1]
        self._reupload_meshes()
        return True

    def redo(self):
        if not self._redo_stack:
            return False
        snap = self._redo_stack.pop()
        self.objects = snap
        self._undo_stack.append(snap)
        self._reupload_meshes()
        return True