"""
Ray-based vertex AND face selection engine.

Provides a ``VertexSelector`` that casts a ray from the camera through the
hand's 3-D world position and finds the nearest mesh vertex within a
configurable distance threshold.

Also provides ``FaceSelector`` for picking the nearest triangle face
(used by the Topology tool for extrusion / splitting).

Coordinate flow
---------------
``hand_pos`` is already in **world space** (produced by the cursor mapping
in ``run.py`` — ``gl_x * 3``, ``gl_y * 2.5``, palm-scale Z).  The ray
originates at the camera position and points *through* the hand toward
the scene.

Ray–point distance
------------------
For a ray $(O, \\hat{D})$ and a point $P$:

.. math::

    t = (P - O) \\cdot \\hat{D}

    d = \\|P - (O + t\\,\\hat{D})\\|

Vertices behind the camera ($t < 0$) are ignored.

Example
-------
    selector = VertexSelector()
    ray = get_ray_from_hand(cursor_pos, camera, proj)
    idx = selector.find_nearest_vertex(ray, cube_mesh, threshold=0.2)
    if idx is not None:
        print(f"Selected vertex {idx}")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.geometry.mesh import Mesh
from src.renderer.camera_3d import Camera3D


                                                                          
                    
                                                                          

@dataclass(frozen=True, slots=True)
class Ray:
    """An infinite ray defined by an origin and a unit direction vector.

    Attributes
    ----------
    origin : np.ndarray
        ``(3,)`` float32 — the starting point of the ray in world space.
    direction : np.ndarray
        ``(3,)`` float32 — **unit-length** direction the ray travels in.
    """

    origin: np.ndarray
    direction: np.ndarray


                                                                          
                  
                                                                          

def get_ray_from_hand(
    hand_pos: np.ndarray,
    camera: Camera3D,
    projection_matrix: np.ndarray,
) -> Ray:
    """Create a picking ray from the camera through a 3-D hand position.

    Parameters
    ----------
    hand_pos :
        ``(3,)`` array — the hand/cursor position in **world space**.
    camera :
        The scene camera (provides the ray origin via ``camera.position``).
    projection_matrix :
        The 4×4 projection matrix.  Accepted for API completeness / future
        use (e.g. unprojecting screen-space coordinates), but the current
        implementation derives the ray direction directly from world-space
        coordinates, so it is not consumed.

    Returns
    -------
    Ray
        Origin at the camera position; direction pointing from the camera
        toward (and through) ``hand_pos``.
    """
    origin: np.ndarray = camera.position.copy().astype(np.float32)
    direction: np.ndarray = np.asarray(hand_pos, dtype=np.float32) - origin

    length: float = float(np.linalg.norm(direction))
    if length > 0.0:
        direction = direction / length
    else:
                                                                  
        direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    return Ray(origin=origin, direction=direction)


                                                                          
                 
                                                                          

class VertexSelector:
    """Stateless utility that finds the mesh vertex closest to a picking ray.

    All heavy lifting is vectorised with NumPy — no per-vertex Python loop.
    """

    @staticmethod
    def find_nearest_vertex(
        ray: Ray,
        mesh: Mesh,
        threshold: float = 0.5,
    ) -> Optional[int]:
        """Return the index of the vertex nearest to *ray*, or ``None``.

        Instead of returning the first vertex within the threshold, this
        method computes the **angular distance** between the ray direction
        and the direction from the ray origin to each vertex, then returns
        the vertex with the **smallest** angular distance (most precisely
        aligned with the ray).

        Parameters
        ----------
        ray :
            The picking ray (world space, unit direction).
        mesh :
            Target mesh whose ``vertices`` array is tested.
        threshold :
            Maximum perpendicular distance (world-space units) from the ray
            for a vertex to be considered "hit".  Increased default to 0.5
            for easier selection.

        Returns
        -------
        int or None
            Index into ``mesh.vertices`` of the vertex with the smallest
            angular distance from the ray within *threshold*, or ``None``
            if no vertex qualifies.
        """
        verts: np.ndarray = mesh.vertices                               
        to_vert: np.ndarray = verts - ray.origin                        

                                                          
        t: np.ndarray = to_vert @ ray.direction                       

                                                 
        closest: np.ndarray = (
            ray.origin + t[:, np.newaxis] * ray.direction               
        )

                                                                        
        distances: np.ndarray = np.linalg.norm(
            verts - closest, axis=1,                                  
        )

                                                    
        distances[t < 0.0] = np.inf

                                          
                                                                       
                                                                      
                                                      
        to_vert_lengths: np.ndarray = np.linalg.norm(to_vert, axis=1)        
                                                                   
        safe_lengths = np.where(to_vert_lengths > 0.0, to_vert_lengths, 1.0)
        to_vert_normalised: np.ndarray = to_vert / safe_lengths[:, np.newaxis]         
        cos_angles: np.ndarray = to_vert_normalised @ ray.direction        
                                                 
        cos_angles = np.clip(cos_angles, -1.0, 1.0)
        angular_distances: np.ndarray = np.arccos(cos_angles)                

                                                                            
        angular_distances[distances > threshold] = np.inf
        angular_distances[t < 0.0] = np.inf
        angular_distances[to_vert_lengths == 0.0] = np.inf

        min_idx: int = int(np.argmin(angular_distances))
        if angular_distances[min_idx] < np.inf:
            return min_idx
        return None

                                                                         
    __call__ = find_nearest_vertex

    @staticmethod
    def magnetic_snap(
        ray: Ray,
        mesh: Mesh,
        cursor_pos: np.ndarray,
        threshold: float = 0.5,
    ) -> tuple[np.ndarray, Optional[int]]:
        """Return a (possibly snapped) cursor position and the snapped vertex index.

        If the cursor (via the picking ray) is within *threshold* of a mesh
        vertex, the returned position is **locked exactly to that vertex**
        so the user feels a clear "snap".  Otherwise the original
        *cursor_pos* is returned unchanged.

        This makes vertex editing much more reliable — the cursor "magnetises"
        to the nearest vertex, eliminating jitter and near-misses.

        Parameters
        ----------
        ray :
            The picking ray (world space, unit direction).
        mesh :
            Target mesh whose ``vertices`` array is tested.
        cursor_pos :
            The current ``(3,)`` float32 cursor position in world space.
        threshold :
            Maximum perpendicular distance for magnetic snapping.

        Returns
        -------
        tuple[np.ndarray, Optional[int]]
            ``(snapped_position, vertex_index)`` — the vertex index is
            ``None`` when no snap occurred.
        """
        idx = VertexSelector.find_nearest_vertex(ray, mesh, threshold=threshold)
        if idx is not None:
                                                      
            snapped = mesh.vertices[idx].astype(np.float32).copy()
            return snapped, idx
        return np.asarray(cursor_pos, dtype=np.float32), None


                                                                          
               
                                                                          

def snap_to_grid(
    position: np.ndarray,
    size: float = 0.5,
) -> np.ndarray:
    """Snap a 3-D position to the nearest grid intersection.

    Each component is independently rounded to the nearest multiple of
    *size*.  Activated at the call-site when the Shift key is held
    (checked via ``glfw.get_key``).

    Parameters
    ----------
    position :
        ``(3,)`` float32 world-space coordinate.
    size :
        Grid cell size in world-space units.

    Returns
    -------
    np.ndarray
        ``(3,)`` float32 snapped position.
    """
    return np.round(np.asarray(position, dtype=np.float32) / size) * size


                                                                          
                                   
                                                                          

class FaceSelector:
    """Pick the nearest triangle face to a cursor position.

    The selector computes face centres from the mesh's vertex + face
    arrays and returns the index of the face whose centre is closest
    to the given world-space point.
    """

    @staticmethod
    def find_nearest_face(
        cursor_world: np.ndarray,
        mesh: Mesh,
        model_matrix: np.ndarray,
        threshold: float = 1.0,
    ) -> Optional[int]:
        """Return the face index nearest to *cursor_world*, or ``None``.

        Parameters
        ----------
        cursor_world :
            ``(3,)`` float32 world-space cursor position.
        mesh :
            The target mesh.
        model_matrix :
            4×4 model matrix used to transform mesh vertices to world space.
        threshold :
            Maximum distance from the cursor to a face centre for selection.

        Returns
        -------
        int or None
            Index into ``mesh.faces``, or ``None`` if nothing is within range.
        """
        if len(mesh.faces) == 0:
            return None

                                               
        ones = np.ones((len(mesh.vertices), 1), dtype=np.float32)
        hom = np.hstack([mesh.vertices, ones])          
        world_verts = (model_matrix @ hom.T).T[:, :3]          

                              
        v0 = world_verts[mesh.faces[:, 0]]          
        v1 = world_verts[mesh.faces[:, 1]]
        v2 = world_verts[mesh.faces[:, 2]]
        centres = (v0 + v1 + v2) / 3.0          

                                            
        diffs = centres - np.asarray(cursor_world, dtype=np.float32)
        dists = np.linalg.norm(diffs, axis=1)        

        min_idx = int(np.argmin(dists))
        if dists[min_idx] <= threshold:
            return min_idx
        return None

    @staticmethod
    def find_nearest_edge(
        cursor_world: np.ndarray,
        mesh: Mesh,
        model_matrix: np.ndarray,
        threshold: float = 0.5,
    ) -> Optional[tuple[int, int]]:
        """Return the edge (v0, v1) nearest to *cursor_world*, or ``None``.

        Parameters
        ----------
        cursor_world :
            ``(3,)`` float32 world-space cursor position.
        mesh :
            The target mesh.
        model_matrix :
            4×4 model matrix for world-space transform.
        threshold :
            Maximum distance for edge selection.

        Returns
        -------
        tuple[int, int] or None
            Vertex index pair of the nearest edge, or ``None``.
        """
        if len(mesh.faces) == 0:
            return None

        ones = np.ones((len(mesh.vertices), 1), dtype=np.float32)
        hom = np.hstack([mesh.vertices, ones])
        world_verts = (model_matrix @ hom.T).T[:, :3]

        cursor = np.asarray(cursor_world, dtype=np.float32)

                              
        edge_set: set[tuple[int, int]] = set()
        for face in mesh.faces:
            for i in range(3):
                a, b = int(face[i]), int(face[(i + 1) % 3])
                edge_set.add((min(a, b), max(a, b)))

        best_dist = threshold
        best_edge: Optional[tuple[int, int]] = None
        for a, b in edge_set:
            mid = (world_verts[a] + world_verts[b]) / 2.0
            d = float(np.linalg.norm(cursor - mid))
            if d < best_dist:
                best_dist = d
                best_edge = (a, b)

        return best_edge
    

class ObjectSelector:
    """Selects the nearest object based on Euclidean distance to the cursor."""
    
    def __init__(self) -> None:
        pass

    def update(
        self, 
        cursor_pos: np.ndarray, 
        objects: Any, 
        threshold: float = 1.0
    ) -> Optional[int]:
        """
        Find closest object ID to cursor_pos (3D).
        """
        nearest_id = None
        min_dist = threshold
        
                                         
        obj_iter = objects.values() if isinstance(objects, dict) else objects
        
        for obj in obj_iter:
                                                                   
            pos = getattr(obj, 'display_position', getattr(obj, 'position', None))
            if pos is None: continue
            
            dist = float(np.linalg.norm(pos - cursor_pos))
            if dist < min_dist:
                min_dist = dist
                nearest_id = obj.id
                
        return nearest_id