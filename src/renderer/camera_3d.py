"""
3-D camera providing View and Projection matrices for the OpenGL renderer.

Uses pure NumPy matrix math — no heavy linear-algebra dependency is required.

Default placement
-----------------
* **Position** : $(0, 0, 5)$
* **Target**   : $(0, 0, 0)$ (the origin)
* **Up**       : $(0, 1, 0)$
* **FOV**      : $45^\\circ$ vertical
* **Aspect**   : ``settings.frame_width / settings.frame_height``

Both matrices are returned as column-major ``np.float32`` arrays that can
be uploaded directly to an OpenGL uniform with ``glUniformMatrix4fv``.

Example
-------
    cam = Camera3D()
    view = cam.get_view_matrix()          # (4,4) float32
    proj = cam.get_projection_matrix()    # (4,4) float32
"""

from __future__ import annotations

import math

import numpy as np

from src.utils.config import settings


class Camera3D:
    """Perspective camera with configurable position, target and FOV."""

    def __init__(
        self,
        position: tuple[float, float, float] = (0.0, 0.0, 5.0),
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        up: tuple[float, float, float] = (0.0, 1.0, 0.0),
        fov_deg: float = 45.0,
        aspect_ratio: float | None = None,
        near: float = 0.1,
        far: float = 100.0,
    ) -> None:
        """
        Parameters
        ----------
        position :
            Camera location in world space.
        target :
            Point the camera looks at.
        up :
            World up vector (usually +Y).
        fov_deg :
            Vertical field of view in **degrees**.
        aspect_ratio :
            Width / height.  Defaults to ``settings.frame_width / settings.frame_height``.
        near, far :
            Near / far clipping planes.
        """
        self.position: np.ndarray = np.array(position, dtype=np.float32)
        self.target: np.ndarray = np.array(target, dtype=np.float32)
        self.up: np.ndarray = np.array(up, dtype=np.float32)

        self.fov_deg: float = fov_deg
        self.aspect_ratio: float = (
            aspect_ratio
            if aspect_ratio is not None
            else settings.frame_width / settings.frame_height
        )
        self.near: float = near
        self.far: float = far

                                                                          
                
                                                                          

    def get_view_matrix(self) -> np.ndarray:
        """Return a 4×4 *look-at* view matrix (column-major, float32).

        Follows the classic gluLookAt convention:

        .. math::

            V = \\begin{bmatrix}
                r_x & r_y & r_z & -\\mathbf{r}\\cdot\\mathbf{eye}\\\\
                u_x & u_y & u_z & -\\mathbf{u}\\cdot\\mathbf{eye}\\\\
                -f_x & -f_y & -f_z & \\mathbf{f}\\cdot\\mathbf{eye}\\\\
                0 & 0 & 0 & 1
            \\end{bmatrix}
        """
        return _look_at(self.position, self.target, self.up)

    def get_projection_matrix(self) -> np.ndarray:
        """Return a 4×4 perspective projection matrix (column-major, float32).

        .. math::

            P = \\begin{bmatrix}
                \\frac{1}{a \\tan(\\theta/2)} & 0 & 0 & 0\\\\
                0 & \\frac{1}{\\tan(\\theta/2)} & 0 & 0\\\\
                0 & 0 & \\frac{-(f+n)}{f-n} & \\frac{-2fn}{f-n}\\\\
                0 & 0 & -1 & 0
            \\end{bmatrix}
        """
        return _perspective(self.fov_deg, self.aspect_ratio, self.near, self.far)

                                                                          
                          
                                                                          

    def set_position(self, x: float, y: float, z: float) -> None:
        self.position[:] = (x, y, z)

    def set_target(self, x: float, y: float, z: float) -> None:
        self.target[:] = (x, y, z)

    def set_fov(self, fov_deg: float) -> None:
        self.fov_deg = fov_deg

    def set_aspect_ratio(self, width: int, height: int) -> None:
        """Recompute the aspect ratio (e.g. after a window resize)."""
        if height == 0:
            raise ValueError("Height must be > 0 for aspect ratio.")
        self.aspect_ratio = width / height

                                                                          
                    
                                                                          

    def __repr__(self) -> str:
        return (
            f"Camera3D(pos={self.position.tolist()}, "
            f"target={self.target.tolist()}, "
            f"fov={self.fov_deg}°, aspect={self.aspect_ratio:.4f})"
        )


                                                                          
                                              
                                                                          

def _normalize(v: np.ndarray) -> np.ndarray:
    """Return the unit vector of *v*, or the zero vector if ||v|| == 0."""
    n: float = np.linalg.norm(v)
    return v / n if n != 0.0 else v


def _look_at(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
    """Build a 4×4 look-at view matrix (column-major, float32)."""
    f: np.ndarray = _normalize(target - eye)                 
    r: np.ndarray = _normalize(np.cross(f, up))             
    u: np.ndarray = np.cross(r, f)                                   

                                                           
    mat = np.eye(4, dtype=np.float32)
    mat[0, 0:3] = r
    mat[1, 0:3] = u
    mat[2, 0:3] = -f

    mat[0, 3] = -np.dot(r, eye)
    mat[1, 3] = -np.dot(u, eye)
    mat[2, 3] = np.dot(f, eye)

    return mat


def _perspective(
    fov_deg: float,
    aspect: float,
    near: float,
    far: float,
) -> np.ndarray:
    """Build a 4×4 perspective projection matrix (column-major, float32)."""
    fov_rad: float = math.radians(fov_deg)
    tan_half: float = math.tan(fov_rad / 2.0)

    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = 1.0 / (aspect * tan_half)
    mat[1, 1] = 1.0 / tan_half
    mat[2, 2] = -(far + near) / (far - near)
    mat[2, 3] = -(2.0 * far * near) / (far - near)
    mat[3, 2] = -1.0

    return mat