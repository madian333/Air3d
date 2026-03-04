"""
OBJ Importer — pure-Python Wavefront OBJ loader for Air3D.

Parses ``v``, ``vn`` and ``f`` lines from a ``.obj`` file with no external
dependencies.  Quads and n-gons are triangulated by fan decomposition.

The parsed mesh is:
  1. **Centred** at the origin (subtract barycentre).
  2. **Normalised** so its bounding-sphere radius equals ``_TARGET_RADIUS``
     (default 1.0 world units), making every model the same rough size
     regardless of whatever scale the exporting tool used.
  3. Returned as an **uploaded** :class:`src.geometry.mesh.Mesh` ready for
     the OpenGL renderer.

Example
-------
    from src.utils.importer import Importer
    from pathlib import Path

    mesh = Importer.load_obj(Path("imports/my_model.obj"))
    if mesh is not None:
        scene.add_object(mesh, position=np.zeros(3), color=(0.4, 0.9, 0.7))
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


                                                                  
_TARGET_RADIUS: float = 1.0

                                                                  
IMPORT_COLOR = (0.35, 0.80, 0.70)


class Importer:
    """Static utility for loading ``.obj`` files into the Air3D scene."""

                                                                          
                
                                                                          

    @staticmethod
    def scan_folder(folder: str | Path) -> List[Path]:
        """Return a sorted list of ``.obj`` files inside *folder*.

        Parameters
        ----------
        folder :
            Directory to scan.  Created automatically if it does not exist.

        Returns
        -------
        list[Path]
            Sorted list of ``.obj`` paths.  Empty if none found.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        return sorted(folder.glob("*.obj"))

    @staticmethod
    def load_obj(path: str | Path) -> Optional[object]:
        """Parse a Wavefront ``.obj`` file and return an uploaded ``Mesh``.

        Supported directives
        --------------------
        ``v x y z``      — vertex position
        ``vn x y z``     — vertex normal (optional; recomputed if absent)
        ``f i j k ...``  — face (1-based indices, fan-triangulated)

        Face index formats supported:
        ``f 1 2 3``, ``f 1/1 2/2 3/3``, ``f 1//1 2//2 3//3``,
        ``f 1/1/1 2/2/2 3/3/3``

        Parameters
        ----------
        path :
            Path to the ``.obj`` file.

        Returns
        -------
        Mesh | None
            Fully uploaded GPU mesh, or ``None`` if parsing fails.
        """
        from src.geometry.mesh import Mesh                                  

        path = Path(path)
        if not path.exists():
            print(f"[Importer] File not found: {path}")
            return None

        try:
            raw_verts: List[List[float]] = []
            raw_normals: List[List[float]] = []
            face_vert_idxs: List[List[int]] = []                           
            face_norm_idxs: List[List[int]] = []                                          

            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue

                    parts = line.split()
                    directive = parts[0].lower()

                    if directive == "v":
                        raw_verts.append([float(x) for x in parts[1:4]])

                    elif directive == "vn":
                        raw_normals.append([float(x) for x in parts[1:4]])

                    elif directive == "f":
                                                                           
                        v_idxs, n_idxs = [], []
                        for tok in parts[1:]:
                            sub = tok.split("/")
                            v_idxs.append(int(sub[0]) - 1)                     
                            if len(sub) == 3 and sub[2]:
                                n_idxs.append(int(sub[2]) - 1)
                            elif len(sub) == 2 and sub[1]:
                                                              
                                n_idxs.append(-1)
                            else:
                                n_idxs.append(-1)
                        face_vert_idxs.append(v_idxs)
                        face_norm_idxs.append(n_idxs)

            if not raw_verts or not face_vert_idxs:
                print(f"[Importer] No geometry in {path.name} — skipping.")
                return None

            vertices = np.array(raw_verts, dtype=np.float32)

                                                                          
            tri_faces: List[List[int]] = []
            for poly in face_vert_idxs:
                if len(poly) < 3:
                    continue
                                       
                for k in range(1, len(poly) - 1):
                    tri_faces.append([poly[0], poly[k], poly[k + 1]])

            if not tri_faces:
                print(f"[Importer] Could not triangulate {path.name}.")
                return None

            faces = np.array(tri_faces, dtype=np.uint32)

                                                      
            n_verts = len(vertices)
            faces = np.clip(faces, 0, n_verts - 1)

                                      
            vertices = Importer._normalise(vertices)

                                  
            mesh = Mesh(vertices, faces)
            mesh.compute_normals()
            mesh.upload()

            print(
                f"[Importer] Loaded '{path.name}' — "
                f"{n_verts} verts, {len(tri_faces)} tris."
            )
            return mesh

        except Exception as exc:                
            print(f"[Importer] Failed to load '{path.name}': {exc}")
            return None

                                                                          
                     
                                                                          

    @staticmethod
    def _normalise(vertices: np.ndarray) -> np.ndarray:
        """Centre and scale *vertices* so the bounding sphere == _TARGET_RADIUS."""
                          
        centre = vertices.mean(axis=0)
        vertices = vertices - centre

                                
        radii = np.linalg.norm(vertices, axis=1)
        max_r = float(radii.max())
        if max_r > 1e-9:
            vertices = vertices * (_TARGET_RADIUS / max_r)

        return vertices.astype(np.float32)