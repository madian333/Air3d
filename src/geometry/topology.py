"""
Topology-editing operations: face extrusion, edge splitting, and buffer reallocation.

These functions **mutate** a :class:`~src.geometry.mesh.Mesh` *in-place* —
they grow the CPU-side ``vertices`` / ``faces`` / ``normals`` arrays and
then **re-upload** the entire VBO + EBO via ``glBufferData`` because the
old fixed-size GPU buffers are too small to hold the new geometry.

Why full re-upload?
-------------------
``Mesh`` stores NumPy ``ndarray`` objects of fixed length.  Adding a vertex
means allocating a *larger* array (``np.concatenate``).  On the GPU side
the VBO was sized for the original vertex count, so we must call
``glBufferData`` again — ``glBufferSubData`` can only write *within* the
existing allocation.  For interactive sculpting at typical mesh sizes
(< 10 k verts) this is well within frame-budget.

Winding order
-------------
All new faces are wound **counter-clockwise** (CCW), consistent with the
rest of the project.

Example
-------
    from src.geometry.topology import extrude_face, split_edge

    extrude_face(cube_mesh, face_index=0, distance=0.3)
    split_edge(cube_mesh, v0=0, v1=1)
"""

from __future__ import annotations

import ctypes

import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_DYNAMIC_DRAW,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FLOAT,
    GL_UNSIGNED_INT,
    glBindBuffer,
    glBindVertexArray,
    glBufferData,
    glEnableVertexAttribArray,
    glVertexAttribPointer,
)

from src.geometry.mesh import Mesh


                                                                          
                      
                                                                          

def _reupload(mesh: Mesh) -> None:
    """Recompute normals and re-upload the *entire* VBO + EBO to the GPU.

    Call this after any operation that changes the vertex or face count.
    The VAO binding and attribute layout remain the same — only the buffer
    *contents* and *sizes* change.

    If the mesh has not been uploaded yet (``vao == 0``) this is a no-op;
    topology edits can still be performed on CPU-only meshes.
    """
    mesh.compute_normals()

    if mesh.vao == 0:
        return                                  

    interleaved: np.ndarray = np.hstack(
        [mesh.vertices, mesh.normals],
    ).astype(np.float32)

    indices: np.ndarray = mesh.faces.flatten().astype(np.uint32)
    mesh.count = indices.size

    usage = GL_DYNAMIC_DRAW                                

    glBindVertexArray(mesh.vao)

                             
    glBindBuffer(GL_ARRAY_BUFFER, mesh._vbo)
    glBufferData(GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, usage)

    stride: int = 6 * 4                      
    glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1, 3, GL_FLOAT, False, stride, ctypes.c_void_p(3 * 4))
    glEnableVertexAttribArray(1)

                             
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh._ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_DYNAMIC_DRAW)

    glBindVertexArray(0)
    mesh._dynamic = True


                                                                          
                
                                                                          

def extrude_face(mesh: Mesh, face_index: int, distance: float) -> None:
    """Extrude a triangular face outward by *distance* along its normal.

    The operation adds **3 new vertices** (the extruded triangle) and
    **3 new side-faces** (connecting old → new edges), replacing the
    original face with the top cap.

    Resulting topology change::

        +3 vertices   (extruded copies of the original triangle)
        +3 faces      (side quads split into 2 triangles each = 6 tri,
                       minus the 1 replaced top → net +3 × 2 − 1 = +5)

    Actually, the original face is *replaced* by the top cap and 3 side
    quads are added (each quad = 2 triangles → 6 new triangles).  The face
    array therefore grows by 6 rows.

    Parameters
    ----------
    mesh :
        Mesh to modify **in place**.
    face_index :
        Index into ``mesh.faces`` selecting the triangle to extrude.
    distance :
        Extrusion distance along the face normal.  Positive → outward.

    Raises
    ------
    IndexError
        If *face_index* is out of range.
    """
    if face_index < 0 or face_index >= len(mesh.faces):
        raise IndexError(
            f"face_index {face_index} out of range [0, {len(mesh.faces) - 1}]."
        )

                                      
    i0, i1, i2 = mesh.faces[face_index]
    p0 = mesh.vertices[i0]
    p1 = mesh.vertices[i1]
    p2 = mesh.vertices[i2]

                                         
    edge1 = p1 - p0
    edge2 = p2 - p0
    normal = np.cross(edge1, edge2)
    length = np.linalg.norm(normal)
    if length > 0.0:
        normal = normal / length
    else:
        normal = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    offset: np.ndarray = normal * distance

                           
    np0 = (p0 + offset).astype(np.float32)
    np1 = (p1 + offset).astype(np.float32)
    np2 = (p2 + offset).astype(np.float32)

    base: int = len(mesh.vertices)                             
    ni0 = base
    ni1 = base + 1
    ni2 = base + 2

                         
    mesh.vertices = np.concatenate(
        [mesh.vertices, np.array([np0, np1, np2], dtype=np.float32)],
        axis=0,
    )
    mesh.normals = np.concatenate(
        [mesh.normals, np.zeros((3, 3), dtype=np.float32)],
        axis=0,
    )

                                                               
    mesh.faces[face_index] = [ni0, ni1, ni2]

                                                            
                                                           
                                                                 
                                              
    side_tris: list[list[int]] = []
    for a, b, na, nb in [
        (i0, i1, ni0, ni1),
        (i1, i2, ni1, ni2),
        (i2, i0, ni2, ni0),
    ]:
        side_tris.append([a, b, nb])
        side_tris.append([a, nb, na])

    mesh.faces = np.concatenate(
        [mesh.faces, np.array(side_tris, dtype=np.uint32)],
        axis=0,
    )

                                                      
    _reupload(mesh)


                                                                          
                
                                                                          

def split_edge(mesh: Mesh, v0: int, v1: int) -> int:
    """Insert a new midpoint vertex on the edge between *v0* and *v1*.

    Every face that shares the edge ``(v0, v1)`` is split into **two**
    triangles by replacing the original triangle with two smaller ones
    that share the new midpoint.

    Parameters
    ----------
    mesh :
        Mesh to modify **in place**.
    v0, v1 :
        Vertex indices of the edge endpoints.

    Returns
    -------
    int
        Index of the newly created midpoint vertex.

    Raises
    ------
    IndexError
        If *v0* or *v1* are out of range.
    ValueError
        If no face in the mesh contains the edge ``(v0, v1)``.
    """
    n_verts: int = len(mesh.vertices)
    if v0 < 0 or v0 >= n_verts:
        raise IndexError(f"v0={v0} out of range [0, {n_verts - 1}].")
    if v1 < 0 or v1 >= n_verts:
        raise IndexError(f"v1={v1} out of range [0, {n_verts - 1}].")

                                              
                                                                          
    has_v0: np.ndarray = np.any(mesh.faces == v0, axis=1)        
    has_v1: np.ndarray = np.any(mesh.faces == v1, axis=1)        
    edge_mask: np.ndarray = has_v0 & has_v1                      
    affected_indices: np.ndarray = np.nonzero(edge_mask)[0]

    if affected_indices.size == 0:
        raise ValueError(
            f"No face in the mesh contains the edge ({v0}, {v1})."
        )

                                         
    mid: np.ndarray = (
        (mesh.vertices[v0] + mesh.vertices[v1]) / 2.0
    ).astype(np.float32)

    mid_idx: int = len(mesh.vertices)
    mesh.vertices = np.concatenate(
        [mesh.vertices, mid[np.newaxis, :]],
        axis=0,
    )
    mesh.normals = np.concatenate(
        [mesh.normals, np.zeros((1, 3), dtype=np.float32)],
        axis=0,
    )

                                                
    new_faces: list[list[int]] = []
    remove_set: set[int] = set()

    for fi in affected_indices:
        a, b, c = mesh.faces[fi].tolist()

                                                                   
                                                       
        if (a == v0 and b == v1) or (a == v1 and b == v0):
                                            
                                               
                                             
            new_faces.append([a, mid_idx, c])
            new_faces.append([mid_idx, b, c])
            remove_set.add(fi)
        elif (b == v0 and c == v1) or (b == v1 and c == v0):
                                            
            new_faces.append([a, b, mid_idx])
            new_faces.append([a, mid_idx, c])
            remove_set.add(fi)
        elif (a == v0 and c == v1) or (a == v1 and c == v0):
                                            
            new_faces.append([a, b, mid_idx])
            new_faces.append([mid_idx, b, c])
            remove_set.add(fi)

                                          
    keep_mask: np.ndarray = np.ones(len(mesh.faces), dtype=bool)
    keep_mask[list(remove_set)] = False

    mesh.faces = np.concatenate(
        [mesh.faces[keep_mask], np.array(new_faces, dtype=np.uint32)],
        axis=0,
    )

                                                      
    _reupload(mesh)

    return mid_idx


                                                                          
                  
                                                                          

def duplicate_mesh(source: Mesh) -> Mesh:
    """Create a CPU-only deep copy of *source* (not uploaded to GPU).

    The caller must call ``mesh.compute_normals()`` and ``mesh.upload()``
    on the returned mesh before rendering.

    Parameters
    ----------
    source :
        The mesh to duplicate.

    Returns
    -------
    Mesh
        A new ``Mesh`` with independent copies of vertices, faces, normals.
    """
    return Mesh(
        vertices=source.vertices.copy(),
        faces=source.faces.copy(),
        normals=source.normals.copy(),
    )


                                                                          
                                            
                                                                          

def merge_meshes(mesh_a: Mesh, mesh_b: Mesh) -> Mesh:
    """Combine two meshes into one by concatenating their geometry.

    Face indices from *mesh_b* are offset by the vertex count of
    *mesh_a*.  The result is a **single** ``Mesh`` containing all
    triangles from both inputs — a simple "union" suitable for
    architectural assembly.

    Neither input mesh is modified.

    Parameters
    ----------
    mesh_a, mesh_b :
        The two meshes to merge.

    Returns
    -------
    Mesh
        A new (CPU-only) mesh.  Call ``compute_normals()`` + ``upload()``
        before rendering.
    """
    offset: int = len(mesh_a.vertices)
    vertices = np.concatenate([mesh_a.vertices, mesh_b.vertices], axis=0)
    faces = np.concatenate(
        [mesh_a.faces, mesh_b.faces + offset],
        axis=0,
    )
    result = Mesh(vertices=vertices.astype(np.float32),
                  faces=faces.astype(np.uint32))
    result.compute_normals()
    return result


                                                                          
             
                                                                          

def delete_face(mesh: Mesh, face_index: int) -> None:
    """Remove a single face from the mesh (in-place).

    Parameters
    ----------
    mesh :
        Mesh to modify.
    face_index :
        Index of the face to remove.

    Raises
    ------
    IndexError
        If *face_index* is out of range.
    """
    if face_index < 0 or face_index >= len(mesh.faces):
        raise IndexError(
            f"face_index {face_index} out of range [0, {len(mesh.faces) - 1}]."
        )
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[face_index] = False
    mesh.faces = mesh.faces[keep]
    _reupload(mesh)
