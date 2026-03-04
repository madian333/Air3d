"""
Mesh exporter — OBJ, binary STL, and Blender output for the Air3D scene.

Traverses every ``SceneObject`` in a ``Scene``, bakes each object's model
matrix into its vertex positions, and writes the combined geometry to disk.

OBJ format
----------
Wavefront OBJ with ``g <object_id>`` groups per scene object.  Vertex
indices are offset so that multiple meshes combine into one valid file.

Binary STL format
-----------------
Standard 80-byte header + per-triangle records (normal + 3 vertices + 2-byte
attribute).  Suitable for 3-D printing — all triangles are written with
CCW normals pointing outward.

Blender export
--------------
Exports an OBJ file and generates a companion Python script that imports the
OBJ into Blender and saves as ``.blend``.  If Blender is installed and on
the system PATH, the conversion happens automatically in the background.

Example
-------
    from src.utils.exporter import Exporter

    Exporter.export_to_obj(scene, "exports/scene.obj")
    Exporter.export_to_stl(scene, "exports/scene.stl")
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import textwrap
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.interaction.manager import Scene


class Exporter:
    """Static utility for writing Scene geometry to common mesh file formats."""

                                                                          
                   
                                                                          

    @staticmethod
    def export_to_obj(scene: "Scene", filepath: str | Path) -> None:
        """Combine all scene meshes into a single ``.obj`` file.

        Each ``SceneObject``'s model matrix is baked into vertex positions
        so the export reflects on-screen placement.

        Parameters
        ----------
        scene :
            The ``Scene`` instance to export.
        filepath :
            Destination path.  Parent directories are created if necessary.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = [
            "# Air3D OBJ export",
            f"# Objects: {len(scene)}",
            "",
        ]

        vertex_offset: int = 0                                           

        for obj in scene.objects:
            mesh = obj.mesh
            model = obj.model_matrix               

                                              
            ones = np.ones((len(mesh.vertices), 1), dtype=np.float32)
            hom = np.hstack([mesh.vertices, ones])          
            world_verts = (model @ hom.T).T[:, :3]          

                                                                     
            normal_mat = np.linalg.inv(model[:3, :3]).T
            world_normals = (normal_mat @ mesh.normals.T).T          
                          
            norms = np.linalg.norm(world_normals, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            world_normals = world_normals / norms

            lines.append(f"g object_{obj.id}")

                      
            for v in world_verts:
                lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")

                     
            for n in world_normals:
                lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")

                                                                        
            for face in mesh.faces:
                i0 = face[0] + vertex_offset + 1
                i1 = face[1] + vertex_offset + 1
                i2 = face[2] + vertex_offset + 1
                lines.append(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}")

            lines.append("")
            vertex_offset += len(mesh.vertices)

        filepath.write_text("\n".join(lines), encoding="utf-8")
        print(f"[Exporter] OBJ saved → {filepath}  ({vertex_offset} verts)")

                                                                          
                
                                                                          

    @staticmethod
    def export_to_stl(scene: "Scene", filepath: str | Path) -> None:
        """Write a binary STL file combining all scene meshes.

        Parameters
        ----------
        scene :
            The ``Scene`` instance to export.
        filepath :
            Destination path.  Parent directories are created if necessary.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

                                                             
        triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for obj in scene.objects:
            mesh = obj.mesh
            model = obj.model_matrix

                                              
            ones = np.ones((len(mesh.vertices), 1), dtype=np.float32)
            hom = np.hstack([mesh.vertices, ones])
            world_verts = (model @ hom.T).T[:, :3]

            for face in mesh.faces:
                v0 = world_verts[face[0]]
                v1 = world_verts[face[1]]
                v2 = world_verts[face[2]]

                                                   
                edge1 = v1 - v0
                edge2 = v2 - v0
                normal = np.cross(edge1, edge2)
                length = float(np.linalg.norm(normal))
                if length > 0:
                    normal = normal / length
                else:
                    normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)

                triangles.append((normal, v0, v1, v2))

        num_triangles = len(triangles)

        with open(filepath, "wb") as f:
                            
            header = b"Air3D binary STL export" + b"\x00" * (80 - 23)
            f.write(header)

                                        
            f.write(struct.pack("<I", num_triangles))

                                                                                        
            for normal, v0, v1, v2 in triangles:
                f.write(struct.pack(
                    "<12fH",
                    normal[0], normal[1], normal[2],
                    v0[0], v0[1], v0[2],
                    v1[0], v1[1], v1[2],
                    v2[0], v2[1], v2[2],
                    0,                        
                ))

        print(
            f"[Exporter] STL saved → {filepath}  "
            f"({num_triangles} triangles)"
        )

                                                                          
                                                           
                                                                          

    @staticmethod
    def export_to_blend(
        scene: "Scene",
        filepath: str | Path,
        *,
        background: bool = True,
    ) -> str:
        """Export the full scene to a Blender-ready package.

        1. Writes an intermediate ``.obj`` alongside the target path.
        2. Generates a Blender Python import script.
        3. If Blender is on the system PATH, runs headless conversion
           in a background thread so the hand-tracking loop stays smooth.

        Parameters
        ----------
        scene :
            The ``Scene`` instance to export.
        filepath :
            Target ``.blend`` path.  Parent directories are created as needed.
        background :
            When ``True`` (default) the Blender subprocess runs in a
            daemon thread.  Set to ``False`` for synchronous conversion.

        Returns
        -------
        str
            The basename of the exported file (e.g. ``"air3d_scene_20260226.obj"``).
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

                                                                
        obj_path = filepath.with_suffix(".obj")
        Exporter.export_to_obj(scene, obj_path)

                                                   
        blend_path = filepath.with_suffix(".blend")
        Exporter._write_blender_script(obj_path, blend_path)

                                                     
        Exporter._try_blender_convert(obj_path, blend_path, background=background)

        return obj_path.name

    @staticmethod
    def export_single_to_blend(
        scene: "Scene",
        obj_id: int,
        filepath: str | Path,
        *,
        background: bool = True,
    ) -> str:
        """Export a single scene object to a Blender-ready package.

        Creates a temporary single-object view and delegates to
        :meth:`export_to_blend`.

        Parameters
        ----------
        scene :
            The full ``Scene``.
        obj_id :
            ID of the ``SceneObject`` to export.
        filepath :
            Target ``.blend`` path.
        background :
            Run Blender subprocess in a daemon thread.

        Returns
        -------
        str
            Basename of the exported file.
        """
        from src.interaction.manager import Scene, SceneObject

        target = scene.get(obj_id)
        if target is None:
            print(f"[Exporter] Object {obj_id} not found — skipping export.")
            return ""

                                                         
        mini = Scene()
        mini.objects = [target]

        return Exporter.export_to_blend(mini, filepath, background=background)

                                                                          
                               
                                                                          

    @staticmethod
    def _write_blender_script(obj_path: Path, blend_path: Path) -> None:
        """Generate a Python script Blender can run to import the OBJ."""
        script_path = obj_path.with_name(obj_path.stem + "_open_in_blender.py")
        script = textwrap.dedent(f"""\
            # Auto-generated by Air3D — run with:
            #   blender --background --python "{script_path.name}"
            import bpy, os

            # Clear default scene
            bpy.ops.object.select_all(action='SELECT')
            bpy.ops.object.delete(use_global=False)

            # Import OBJ
            obj_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "{obj_path.name}")
            bpy.ops.wm.obj_import(filepath=obj_file)

            # Save as .blend
            blend_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "{blend_path.name}")
            bpy.ops.wm.save_as_mainfile(filepath=blend_file)
            print(f"[Air3D] Blender file saved → {{blend_file}}")
        """)
        script_path.write_text(script, encoding="utf-8")
        print(f"[Exporter] Blender script → {script_path}")

    @staticmethod
    def _try_blender_convert(
        obj_path: Path,
        blend_path: Path,
        *,
        background: bool = True,
    ) -> None:
        """Try to run Blender headlessly to produce the .blend file."""
        blender_exe = shutil.which("blender")
        if blender_exe is None:
            print(
                "[Exporter] Blender not found on PATH — "
                "OBJ + import script saved. Run the script manually in Blender."
            )
            return

        script_path = obj_path.with_name(obj_path.stem + "_open_in_blender.py")
        cmd = [
            blender_exe,
            "--background",
            "--python", str(script_path),
        ]

        def _run() -> None:
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    cwd=str(obj_path.parent),
                )
                if result.returncode == 0:
                    print(f"[Exporter] .blend conversion OK → {blend_path}")
                else:
                    print(
                        f"[Exporter] Blender exited with code {result.returncode}.\n"
                        f"  stderr: {result.stderr[:300]}"
                    )
            except subprocess.TimeoutExpired:
                print("[Exporter] Blender conversion timed out (60 s).")
            except Exception as exc:                
                print(f"[Exporter] Blender conversion failed: {exc}")

        if background:
            t = threading.Thread(target=_run, daemon=True)
            t.start()
        else:
            _run()

