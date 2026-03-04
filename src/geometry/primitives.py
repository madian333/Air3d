"""
Factory functions for common geometric primitives.

Every function returns a fully-populated :class:`~src.geometry.mesh.Mesh`
with positions, CCW-wound face indices, and smooth vertex normals already
computed.

Winding order
-------------
All triangles use **counter-clockwise** (CCW) vertex ordering so that the
outward-facing normal points away from the surface.

Example
-------
    from src.geometry.primitives import create_cube, create_sphere

    cube   = create_cube(1.0)
    sphere = create_sphere(0.5, segments=32)

    cube.upload()
    sphere.upload()
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.geometry.mesh import Mesh


                                                                          
      
                                                                          

def create_cube(side_length: float = 1.0) -> Mesh:
    """Return a unit cube centred at the origin.

    Parameters
    ----------
    side_length :
        Full edge length of the cube.

    Returns
    -------
    Mesh
        A mesh with 24 vertices (4 per face, for flat normals), 12 triangles
        and pre-computed normals.
    """
    h: float = side_length / 2.0

                                                                        
     
                                                                          
              
    vertices = np.array([
                         
        [-h, -h,  h],
        [ h, -h,  h],
        [ h,  h,  h],
        [-h,  h,  h],
                        
        [ h, -h, -h],
        [-h, -h, -h],
        [-h,  h, -h],
        [ h,  h, -h],
                       
        [-h,  h,  h],
        [ h,  h,  h],
        [ h,  h, -h],
        [-h,  h, -h],
                          
        [-h, -h, -h],
        [ h, -h, -h],
        [ h, -h,  h],
        [-h, -h,  h],
                         
        [ h, -h,  h],
        [ h, -h, -h],
        [ h,  h, -h],
        [ h,  h,  h],
                        
        [-h, -h, -h],
        [-h, -h,  h],
        [-h,  h,  h],
        [-h,  h, -h],
    ], dtype=np.float32)

                                
    faces = np.array([
        [ 0,  1,  2], [ 0,  2,  3],          
        [ 4,  5,  6], [ 4,  6,  7],         
        [ 8,  9, 10], [ 8, 10, 11],        
        [12, 13, 14], [12, 14, 15],           
        [16, 17, 18], [16, 18, 19],          
        [20, 21, 22], [20, 22, 23],         
    ], dtype=np.uint32)
             

    mesh = Mesh(vertices=vertices, faces=faces)
    mesh.compute_normals()
    return mesh


                                                                          
                    
                                                                          

def create_sphere(
    radius: float = 0.5,
    segments: int = 32,
    rings: int | None = None,
) -> Mesh:
    """Return a UV-sphere centred at the origin.

    Parameters
    ----------
    radius :
        Sphere radius.
    segments :
        Number of longitudinal slices.
    rings :
        Number of latitudinal rings (defaults to ``segments // 2``).

    Returns
    -------
    Mesh
        A mesh with pre-computed smooth vertex normals.
    """
    if rings is None:
        rings = max(segments // 2, 4)

    verts: list[list[float]] = []
    idxs: list[list[int]] = []

                      
    for i in range(rings + 1):
        phi: float = math.pi * i / rings         
        sin_phi: float = math.sin(phi)
        cos_phi: float = math.cos(phi)

        for j in range(segments + 1):
            theta: float = 2.0 * math.pi * j / segments          
            x: float = radius * sin_phi * math.cos(theta)
            y: float = radius * cos_phi
            z: float = radius * sin_phi * math.sin(theta)
            verts.append([x, y, z])

                                 
    stride: int = segments + 1
    for i in range(rings):
        for j in range(segments):
            first: int = i * stride + j
            second: int = first + stride

                                        
                        
            idxs.append([first, second, first + 1])
                        
            idxs.append([first + 1, second, second + 1])

    vertices_arr = np.array(verts, dtype=np.float32)
    faces_arr = np.array(idxs, dtype=np.uint32)

    mesh = Mesh(vertices=vertices_arr, faces=faces_arr)
    mesh.compute_normals()
    return mesh


                                                                          
          
                                                                          

def create_cylinder(
    radius: float = 0.5,
    height: float = 1.0,
    segments: int = 24,
) -> Mesh:
    """Return an upright cylinder centred at the origin.

    Parameters
    ----------
    radius :
        Cylinder radius.
    height :
        Full height (extends from ``-height/2`` to ``+height/2``).
    segments :
        Number of circumferential slices.

    Returns
    -------
    Mesh
        A mesh with top cap, bottom cap, and side faces.
    """
    h2 = height / 2.0
    verts: list[list[float]] = []
    idxs: list[list[int]] = []

                                       
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        x = radius * math.cos(theta)
        z = radius * math.sin(theta)
        verts.append([x, -h2, z])               
        verts.append([x, h2, z])             

                                          
    for i in range(segments):
        i0 = i * 2
        i1 = i * 2 + 1
        i2 = ((i + 1) % segments) * 2
        i3 = ((i + 1) % segments) * 2 + 1
        idxs.append([i0, i2, i1])
        idxs.append([i1, i2, i3])

                                       
    top_centre = len(verts)
    verts.append([0.0, h2, 0.0])
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        verts.append([radius * math.cos(theta), h2, radius * math.sin(theta)])
    for i in range(segments):
        v_curr = top_centre + 1 + i
        v_next = top_centre + 1 + (i + 1) % segments
        idxs.append([top_centre, v_curr, v_next])

                                                            
    bot_centre = len(verts)
    verts.append([0.0, -h2, 0.0])
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        verts.append([radius * math.cos(theta), -h2, radius * math.sin(theta)])
    for i in range(segments):
        v_curr = bot_centre + 1 + i
        v_next = bot_centre + 1 + (i + 1) % segments
        idxs.append([bot_centre, v_next, v_curr])

    mesh = Mesh(
        vertices=np.array(verts, dtype=np.float32),
        faces=np.array(idxs, dtype=np.uint32),
    )
    mesh.compute_normals()
    return mesh


                                                                          
                       
                                                                          

def create_pyramid(
    base_size: float = 1.0,
    height: float = 1.0,
) -> Mesh:
    """Return a square-based pyramid centred at the origin.

    Parameters
    ----------
    base_size :
        Full edge length of the square base.
    height :
        Apex height above the base centre.

    Returns
    -------
    Mesh
        A mesh with 4 side triangles and 2 base triangles.
    """
    h2 = base_size / 2.0
    y_base = -height / 3.0                                   
    y_apex = height - height / 3.0                      

              
    vertices = np.array([
                                
        [-h2, y_base, -h2],                
        [ h2, y_base, -h2],                 
        [ h2, y_base,  h2],                  
        [-h2, y_base,  h2],                 
              
        [0.0, y_apex, 0.0],     
    ], dtype=np.float32)
             

                                          
    faces = np.array([
                                               
        [0, 2, 1],
        [0, 3, 2],
                    
        [0, 1, 4],
        [1, 2, 4],
        [2, 3, 4],
        [3, 0, 4],
    ], dtype=np.uint32)

    mesh = Mesh(vertices=vertices, faces=faces)
    mesh.compute_normals()
    return mesh


                                                                          
                         
                                                                          

def create_plane(
    width: float = 2.0,
    depth: float = 2.0,
    subdivisions: int = 4,
) -> Mesh:
    """Return a horizontal plane at y=0 centred at the origin.

    Parameters
    ----------
    width :
        Total X extent.
    depth :
        Total Z extent.
    subdivisions :
        Number of subdivisions along each axis.  ``1`` means a single
        quad (2 triangles); ``4`` means a 4×4 grid (32 triangles).

    Returns
    -------
    Mesh
        A flat mesh lying in the XZ plane.
    """
    hw = width / 2.0
    hd = depth / 2.0
    n = subdivisions + 1                     

    verts: list[list[float]] = []
    for iz in range(n):
        for ix in range(n):
            x = -hw + (ix / subdivisions) * width
            z = -hd + (iz / subdivisions) * depth
            verts.append([x, 0.0, z])

    idxs: list[list[int]] = []
    for iz in range(subdivisions):
        for ix in range(subdivisions):
            i0 = iz * n + ix
            i1 = i0 + 1
            i2 = (iz + 1) * n + ix
            i3 = i2 + 1
            idxs.append([i0, i2, i1])
            idxs.append([i1, i2, i3])

    mesh = Mesh(
        vertices=np.array(verts, dtype=np.float32),
        faces=np.array(idxs, dtype=np.uint32),
    )
    mesh.compute_normals()
    return mesh
