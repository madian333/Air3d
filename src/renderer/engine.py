"""
OpenGL 3.3 core-profile renderer using GLFW for window & context management.

Responsibilities
----------------
* Create and manage a GLFW window with an OpenGL 3.3+ core context.
* Compile / link a basic Lambertian vertex + fragment shader program.
* Provide ``prepare_frame()`` — clears colour and depth buffers each tick.
* Provide ``render_mesh(mesh, model, view, projection)`` — uploads matrices
  and issues the draw call for an arbitrary mesh object.
* Render a webcam frame as a 2-D background texture behind the 3-D scene
  using ``glTexSubImage2D`` for high-performance per-frame updates.

Mesh protocol
-------------
Any object passed to ``render_mesh`` must expose:

    vao   : int          – OpenGL Vertex Array Object handle
    count : int          – number of indices (or vertices) to draw
    mode  : int          – GL primitive mode (default ``GL_TRIANGLES``)

This keeps the renderer decoupled from specific mesh implementations.

Example
-------
    from src.renderer.engine import Renderer

    renderer = Renderer()
    renderer.start()          # opens the window
    while not renderer.should_close():
        renderer.prepare_frame()
        renderer.draw_background(bgr_frame)          # webcam feed
        renderer.render_mesh(my_mesh, model, view, proj)
        renderer.end_frame()
    renderer.shutdown()
"""

from __future__ import annotations

import ctypes
from enum import Enum, auto
from typing import Any, Protocol, runtime_checkable

import cv2
import glfw
import numpy as np
from OpenGL.GL import *

from src.utils.config import settings

class RenderMode(Enum):
    SOLID = auto()
    WIREFRAME = auto()
    X_RAY = auto()
    BLUEPRINT = auto()
    PBR = auto()

VERTEX_SHADER_SRC = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
out vec3 vFragPos;
out vec3 vNormal;
void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vFragPos = worldPos.xyz;
    vNormal = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position = uProjection * uView * worldPos;
}
"""

FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 vFragPos;
in vec3 vNormal;
out vec4 FragColor;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform vec3 uObjectColor;
void main() {
    float ambientStrength = 0.15;
    vec3 ambient = ambientStrength * uLightColor;
    vec3 norm = normalize(vNormal);
    float diff = max(dot(norm, normalize(uLightDir)), 0.0);
    vec3 diffuse = diff * uLightColor;
    vec3 result = (ambient + diffuse) * uObjectColor;
    FragColor = vec4(result, 1.0);
}
"""

_BLUEPRINT_VERT_SRC = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
out vec3 vWorldPos;
out vec3 vWorldNormal;
void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position = uProjection * uView * worldPos;
}
"""

_BLUEPRINT_FRAG_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNormal;
out vec4 FragColor;
uniform vec3  uCameraPos;
uniform float uAlpha;
uniform float uFresnelPower;

// Four-state highlight:
//   uState == 0.0  → idle         (dark blue   / cyan rim)
//   uState == 1.0  → hover        (dark red    / bright red rim)
//   uState == 2.0  → locked       (dark orange / vivid orange rim)
//   uState == 3.0  → merge-target (dark green  / bright yellow-green rim)
uniform float uState;

void main() {
    vec3 N = normalize(vWorldNormal);
    vec3 V = normalize(uCameraPos - vWorldPos);

    vec3 baseColor;
    vec3 rimColor;

    if (uState > 2.5) {
        // MERGE-TARGET HOVER — bright yellow-green
        baseColor = vec3(0.05, 0.20, 0.0);
        rimColor  = vec3(0.65, 1.0,  0.25);
    } else if (uState > 1.5) {
        // LOCKED / SELECTED — vivid orange
        baseColor = vec3(0.25, 0.06, 0.0);
        rimColor  = vec3(1.0,  0.55, 0.05);
    } else if (uState > 0.5) {
        // HOVER — bright red
        baseColor = vec3(0.22, 0.0,  0.0);
        rimColor  = vec3(1.0,  0.15, 0.1);
    } else {
        // IDLE — standard blueprint blue
        baseColor = vec3(0.0,  0.05, 0.12);
        rimColor  = vec3(0.0,  0.75, 1.0);
    }

    float fresnel    = pow(1.0 - abs(dot(N, V)), uFresnelPower);
    vec3  finalColor = mix(baseColor, rimColor, fresnel * 2.5);
    float alpha      = clamp(uAlpha + fresnel, 0.2, 0.9);

    FragColor = vec4(finalColor, alpha);
}
"""

_BG_VERT_SRC = """
#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aUV;
out vec2 vUV;
void main() {
    vUV = aUV;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

_BG_FRAG_SRC = """
#version 330 core
in vec2 vUV;
out vec4 FragColor;
uniform sampler2D uBgTexture;
void main() {
    FragColor = texture(uBgTexture, vUV);
}
"""

_VH_VERT_SRC = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform float uPointSize;
out vec3 vColor;
void main() {
    vColor = aColor;
    gl_PointSize = uPointSize;
    gl_Position = uProjection * uView * uModel * vec4(aPos, 1.0);
}
"""

_VH_FRAG_SRC = """
#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    vec2 coord = gl_PointCoord - vec2(0.5);
    if (dot(coord, coord) > 0.25) discard;
    FragColor = vec4(vColor, 1.0);
}
"""
                                                                          
                                                           
                                                                          

_GHOST_VERT_SRC: str = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vFragPos;
out vec3 vNormal;

void main()
{
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vFragPos      = worldPos.xyz;
    vNormal       = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position   = uProjection * uView * worldPos;
}
"""

_GHOST_FRAG_SRC: str = """
#version 330 core

in  vec3 vFragPos;
in  vec3 vNormal;
out vec4 FragColor;

uniform vec3  uLightDir;
uniform vec3  uLightColor;
uniform vec3  uObjectColor;
uniform float uAlpha;

void main()
{
    float ambientStrength = 0.15;
    vec3  ambient = ambientStrength * uLightColor;

    vec3  norm    = normalize(vNormal);
    float diff    = max(dot(norm, normalize(uLightDir)), 0.0);
    vec3  diffuse = diff * uLightColor;

    vec3  result  = (ambient + diffuse) * uObjectColor;
    FragColor     = vec4(result, uAlpha);
}
"""

                                                                          
                                                                  
                                                                          

_XRAY_VERT_SRC: str = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vWorldPos;
out vec3 vWorldNormal;

void main()
{
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos     = worldPos.xyz;
    vWorldNormal  = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position   = uProjection * uView * worldPos;
}
"""

_XRAY_FRAG_SRC: str = """
#version 330 core

in  vec3 vWorldPos;
in  vec3 vWorldNormal;
out vec4 FragColor;

uniform vec3  uCameraPos;
uniform vec3  uObjectColor;
uniform vec3  uLightDir;
uniform vec3  uLightColor;
uniform float uBaseAlpha;    // low base opacity  (e.g. 0.10)
uniform float uEdgeAlpha;    // max opacity at edges (e.g. 0.70)
uniform float uFresnelPower; // exponent controlling edge sharpness

void main()
{
    vec3  N = normalize(vWorldNormal);
    vec3  V = normalize(uCameraPos - vWorldPos);

    // Fresnel-like: surfaces facing away from the camera → more opaque
    float fresnel = pow(1.0 - abs(dot(N, V)), uFresnelPower);
    float alpha   = mix(uBaseAlpha, uEdgeAlpha, fresnel);

    // Subtle Lambertian so shape is still readable
    float diff = max(dot(N, normalize(uLightDir)), 0.0);
    vec3  lit  = (0.25 + 0.75 * diff) * uLightColor * uObjectColor;

    FragColor = vec4(lit, alpha);
}
"""

                                                                          
                                                                     
                                                                          

                                                                          
                                   
                                                                          

@runtime_checkable
class Mesh(Protocol):
    vao: int
    count: int
    @property
    def mode(self) -> int: ...
    
                                                                          
          
                                                                          

class Renderer:
    """GLFW window + OpenGL 3.3 core-profile renderer."""

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        title: str = "Air3D",
        bg_color: tuple[float, float, float, float] = (0.08, 0.08, 0.10, 1.0),
    ) -> None:
        self._width: int = width if width is not None else settings.frame_width
        self._height: int = height if height is not None else settings.frame_height
        self._title: str = title
        self._bg: tuple[float, float, float, float] = bg_color

        self._window: Any | None = None
        self._shader_program: int = 0

                                  
        self._bg_shader: int = 0
        self._bg_vao: int = 0
        self._bg_vbo: int = 0
        self._bg_tex: int = 0
        self._bg_tex_allocated: bool = False

                                
        self._vh_shader: int = 0
        self._vh_vao: int = 0
        self._vh_vbo: int = 0
        self._vh_vert_count: int = 0

                                           
        self._ghost_shader: int = 0

                            
        self._xray_shader: int = 0

                                
        self._blueprint_shader: int = 0

                          
        self._pbr_shader: int = 0

                                         
        self._holo_line_shader: int = 0
        self._holo_joint_shader: int = 0
        self._holo_line_vao: int = 0
        self._holo_line_vbo: int = 0
        self._holo_line_count: int = 0
        self._holo_joint_vao: int = 0
        self._holo_joint_vbo: int = 0
        self._holo_joint_count: int = 0

                               
        self._particle_shader: int = 0
        self._particle_vao: int = 0
        self._particle_vbo: int = 0
        self._particle_count: int = 0

                            
        self._render_mode: RenderMode = RenderMode.BLUEPRINT

                          
        self._light_dir: tuple[float, float, float] = (0.5, 1.0, 0.8)
        self._light_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._object_color: tuple[float, float, float] = (0.6, 0.7, 0.9)

                                                              
        self._ov_tex: int = 0
        self._ov_tex_allocated: bool = False

        # Uniform location cache: {(program, name): location}
        # Populated lazily, avoids 50+ glGetUniformLocation calls/frame.
        self._uloc_cache: dict[tuple[int, str], int] = {}

                                                                          
               
                                                                          

    def start(self) -> None:
        """Initialise GLFW, create a window, compile shaders and set up the
        background-texture quad."""
        if not glfw.init():
            raise RuntimeError("Failed to initialise GLFW.")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)

        self._window = glfw.create_window(
            self._width, self._height, self._title, None, None,
        )
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window.")

        glfw.make_context_current(self._window)
        glfw.set_framebuffer_size_callback(self._window, self._framebuffer_resize_cb)

        glEnable(GL_DEPTH_TEST)
        glClearColor(*self._bg)
        glViewport(0, 0, self._width, self._height)

                                 
        self._shader_program = self._build_shader_program(
            VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC,
        )

                                                   
        self._init_background_quad()

                                               
        self._vh_shader = self._build_shader_program(_VH_VERT_SRC, _VH_FRAG_SRC)
        self._init_vertex_highlight_buffers()

                                                 
        self._ghost_shader = self._build_shader_program(
            _GHOST_VERT_SRC, _GHOST_FRAG_SRC,
        )

                              
        self._xray_shader = self._build_shader_program(
            _XRAY_VERT_SRC, _XRAY_FRAG_SRC,
        )

                                  
        self._blueprint_shader = self._build_shader_program(
            _BLUEPRINT_VERT_SRC, _BLUEPRINT_FRAG_SRC,
        )

                            
        from src.renderer.effects import (
            PBR_VERTEX_SRC, PBR_FRAGMENT_SRC,
            HOLO_LINE_VERT_SRC, HOLO_LINE_FRAG_SRC,
            HOLO_JOINT_VERT_SRC, HOLO_JOINT_FRAG_SRC,
        )
        self._pbr_shader = self._build_shader_program(
            PBR_VERTEX_SRC, PBR_FRAGMENT_SRC,
        )

                                          
        self._holo_line_shader = self._build_shader_program(
            HOLO_LINE_VERT_SRC, HOLO_LINE_FRAG_SRC,
        )
        self._holo_joint_shader = self._build_shader_program(
            HOLO_JOINT_VERT_SRC, HOLO_JOINT_FRAG_SRC,
        )
        self._init_holo_buffers()
        self._init_particle_buffers()

        # Enable VSync — caps FPS to monitor refresh rate (typically 60).
        # Prevents screen tearing and keeps frame pacing smooth.
        glfw.swap_interval(1)

    def should_close(self) -> bool:
        if self._window is None:
            return True
        return bool(glfw.window_should_close(self._window))

    def shutdown(self) -> None:
        """Delete all GPU resources and terminate GLFW."""
        self._release_vertex_highlight_buffers()
        self._release_background_quad()
        self._release_holo_buffers()
        self._release_particle_buffers()
        for prog in (
            self._blueprint_shader, self._xray_shader,
            self._ghost_shader, self._shader_program,
            self._pbr_shader, self._holo_line_shader,
            self._holo_joint_shader, self._particle_shader,
        ):
            if prog:
                glDeleteProgram(prog)
        self._blueprint_shader = 0
        self._xray_shader = 0
        self._ghost_shader = 0
        self._shader_program = 0
        self._pbr_shader = 0
        self._holo_line_shader = 0
        self._holo_joint_shader = 0
        self._particle_shader = 0
        if self._window is not None:
            glfw.destroy_window(self._window)
            self._window = None
        glfw.terminate()

                                                                          
                   
                                                                          

    def prepare_frame(self) -> None:
        """Clear the colour and depth buffers — call once per frame."""
        glfw.poll_events()
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    def end_frame(self) -> None:
        """Swap the front/back buffers — call once per frame after drawing."""
        if self._window is not None:
            glfw.swap_buffers(self._window)

                                                                          
                                         
                                                                          

    def draw_background(self, bgr_frame: np.ndarray) -> None:
        """Render *bgr_frame* as a fullscreen background behind the 3-D scene.

        Uses ``glTexSubImage2D`` on every call after the first to **avoid**
        re-allocating the texture each frame (major performance win).

        Parameters
        ----------
        bgr_frame :
            A BGR ``uint8`` image (OpenCV format) of shape ``(H, W, 3)``.
        """
        h, w = bgr_frame.shape[:2]

        # The background quad UVs are already flipped (V=1 at bottom,
        # V=0 at top), so we upload the frame directly — no cv2.flip needed.
        upload_data: np.ndarray = bgr_frame

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._bg_tex)

        if not self._bg_tex_allocated:
                                                        
            glTexImage2D(
                GL_TEXTURE_2D, 0, GL_RGB, w, h, 0,
                GL_BGR, GL_UNSIGNED_BYTE, upload_data,
            )
            self._bg_tex_allocated = True
        else:
                                                       
            glTexSubImage2D(
                GL_TEXTURE_2D, 0, 0, 0, w, h,
                GL_BGR, GL_UNSIGNED_BYTE, upload_data,
            )

                                                           
        glDisable(GL_DEPTH_TEST)
        glUseProgram(self._bg_shader)
        loc = self._get_uloc(self._bg_shader, "uBgTexture")
        glUniform1i(loc, 0)

        glBindVertexArray(self._bg_vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glBindVertexArray(0)

        glUseProgram(0)
        glEnable(GL_DEPTH_TEST)

                                                                  
        glClear(GL_DEPTH_BUFFER_BIT)

    def draw_overlay(self, bgra_frame: np.ndarray) -> None:
        """Composite a BGRA overlay frame on top of the 3-D scene.

        Draw this **after** all meshes and before ``end_frame()``.
        Transparent (alpha=0) pixels are skipped; the rest are alpha-blended
        over whatever is already in the framebuffer.

        Parameters
        ----------
        bgra_frame :
            A BGRA ``uint8`` image of shape ``(H, W, 4)``.
            Pixels with alpha == 0 are fully transparent.
        """
        h, w = bgra_frame.shape[:2]
        # Quad UVs handle the vertical flip, so upload directly.
        # Skip np.ascontiguousarray when already contiguous (common case).
        upload_ov: np.ndarray = bgra_frame if bgra_frame.flags['C_CONTIGUOUS'] else np.ascontiguousarray(bgra_frame)

                                           
        if self._ov_tex == 0:
            self._ov_tex = int(glGenTextures(1))
            glBindTexture(GL_TEXTURE_2D, self._ov_tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        else:
            glBindTexture(GL_TEXTURE_2D, self._ov_tex)

        if not self._ov_tex_allocated:
            glTexImage2D(
                GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0,
                GL_BGRA, GL_UNSIGNED_BYTE, upload_ov,
            )
            self._ov_tex_allocated = True
        else:
            glTexSubImage2D(
                GL_TEXTURE_2D, 0, 0, 0, w, h,
                GL_BGRA, GL_UNSIGNED_BYTE, upload_ov,
            )

                                                       
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._ov_tex)

        glUseProgram(self._bg_shader)
        loc = self._get_uloc(self._bg_shader, "uBgTexture")
        glUniform1i(loc, 0)

        glBindVertexArray(self._bg_vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glBindVertexArray(0)

        glUseProgram(0)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)


                                                                          
                        
                                                                          

                                                                          
                         
                                                                          

    @property
    def render_mode(self) -> RenderMode:
        """The current visual style."""
        return self._render_mode

    @render_mode.setter
    def render_mode(self, mode: RenderMode) -> None:
        self._render_mode = mode

    def cycle_render_mode(self) -> RenderMode:
        """Advance to the next render mode and return it."""
        modes = list(RenderMode)
        idx = modes.index(self._render_mode)
        self._render_mode = modes[(idx + 1) % len(modes)]
        return self._render_mode

                                                                          
                                                      
                                                                          

    def render_mesh(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        object_color: tuple[float, float, float] | None = None,
        *,
        camera_position: np.ndarray | None = None,
        is_selected=False,
        highlight_state: int = 0,
    ) -> None:
        """Draw a single mesh using the active render mode.

        Parameters
        ----------
        mesh :
            Any object satisfying the ``Mesh`` protocol.
        model, view, projection :
            Standard transform matrices.
        object_color :
            Per-draw albedo override (used by SOLID/WIREFRAME/PBR modes).
        camera_position :
            Required for X_RAY / BLUEPRINT modes (Fresnel needs eye position).
        highlight_state :
            Blueprint-mode three-tier highlight:
            0 = idle (blue), 1 = hover (cyan), 2 = locked/selected (orange).
            Overrides the legacy ``is_selected`` bool.
        """
        if self._render_mode is RenderMode.PBR:
            self._render_mesh_pbr(
                mesh, model, view, projection,
                object_color=object_color,
                camera_position=camera_position,
            )
            return

        if self._render_mode is RenderMode.X_RAY:
            self._render_mesh_xray(
                mesh, model, view, projection,
                object_color=object_color,
                camera_position=camera_position,
            )
            return

        if self._render_mode is RenderMode.BLUEPRINT:
            self._render_mesh_blueprint(
                mesh, model, view, projection,
                object_color=object_color,
                camera_position=camera_position,
                is_selected=is_selected,
                highlight_state=highlight_state,
            )
            return

                                                                  
        if self._render_mode is RenderMode.WIREFRAME:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)

        glUseProgram(self._shader_program)

        self._set_mat4("uModel", model)
        self._set_mat4("uView", view)
        self._set_mat4("uProjection", projection)

        loc_ld = self._get_uloc(self._shader_program, "uLightDir")
        glUniform3f(loc_ld, *self._light_dir)

        loc_lc = self._get_uloc(self._shader_program, "uLightColor")
        glUniform3f(loc_lc, *self._light_color)

        color: tuple[float, float, float] = object_color or self._object_color
        loc_oc = self._get_uloc(self._shader_program, "uObjectColor")
        glUniform3f(loc_oc, *color)

        glBindVertexArray(mesh.vao)
        draw_mode: int = getattr(mesh, "mode", GL_TRIANGLES)
        glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)

        glUseProgram(0)

                                                
        if self._render_mode is RenderMode.WIREFRAME:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

    def _render_mesh_xray(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        object_color: tuple[float, float, float] | None = None,
        camera_position: np.ndarray | None = None,
        base_alpha: float = 0.10,
        edge_alpha: float = 0.70,
        fresnel_power: float = 2.0,
    ) -> None:
        """Draw a mesh with Fresnel-based X-Ray transparency."""
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glUseProgram(self._xray_shader)

        for name, mat in (("uModel", model), ("uView", view), ("uProjection", projection)):
            loc = self._get_uloc(self._xray_shader, name)
            if loc != -1:
                glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

        color: tuple[float, float, float] = object_color or self._object_color
        loc_oc = self._get_uloc(self._xray_shader, "uObjectColor")
        glUniform3f(loc_oc, *color)

        loc_ld = self._get_uloc(self._xray_shader, "uLightDir")
        glUniform3f(loc_ld, *self._light_dir)
        loc_lc = self._get_uloc(self._xray_shader, "uLightColor")
        glUniform3f(loc_lc, *self._light_color)

                                     
        if camera_position is not None:
            loc_cp = self._get_uloc(self._xray_shader, "uCameraPos")
            glUniform3f(loc_cp, float(camera_position[0]),
                        float(camera_position[1]), float(camera_position[2]))

        loc_ba = self._get_uloc(self._xray_shader, "uBaseAlpha")
        glUniform1f(loc_ba, base_alpha)
        loc_ea = self._get_uloc(self._xray_shader, "uEdgeAlpha")
        glUniform1f(loc_ea, edge_alpha)
        loc_fp = self._get_uloc(self._xray_shader, "uFresnelPower")
        glUniform1f(loc_fp, fresnel_power)

        glBindVertexArray(mesh.vao)
        draw_mode: int = getattr(mesh, "mode", GL_TRIANGLES)
        glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)

        glUseProgram(0)
        glDisable(GL_BLEND)

                                                                          
                                                                
                                                                          

    def _render_mesh_blueprint(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        object_color: tuple[float, float, float] | None = None,
        camera_position: np.ndarray | None = None,
        face_alpha: float = 0.4,
        fresnel_power: float = 2.5,
        wire_color: tuple[float, float, float] = (0.9, 0.95, 1.0),
        vertex_point_size: float = 8.0,
        vertex_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        is_selected: bool = False,
        highlight_state: int = 0,
    ) -> None:
        """Draw a mesh combining solid faces, wireframe overlay, and vertex points.

        **Pass 1** — Semi-transparent solid faces with Fresnel edge brightening.
        **Pass 2** — Wireframe edges drawn on top (opaque).
        **Pass 3** — Constant-size vertex points (size 5.0) at every vertex.

        Parameters
        ----------
        highlight_state :
            0 = idle (blue), 1 = hover (cyan-teal), 2 = locked/selected (orange).
            Takes priority over the legacy ``is_selected`` bool when > 0.
        """
        color: tuple[float, float, float] = object_color or self._object_color

                                                          
        state: int = highlight_state if highlight_state > 0 else (2 if is_selected else 0)
                                                                           
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_DEPTH_TEST)
                                                                 
        from OpenGL.GL import GL_CULL_FACE
        glDisable(GL_CULL_FACE)
                                                    
        from OpenGL.GL import glDepthMask, GL_FALSE as _GL_FALSE, GL_TRUE as _GL_TRUE
        glDepthMask(_GL_FALSE)                                           

        glUseProgram(self._blueprint_shader)

        for name, mat in (("uModel", model), ("uView", view), ("uProjection", projection)):
            loc = self._get_uloc(self._blueprint_shader, name)
            if loc != -1:
                glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

        loc_oc = self._get_uloc(self._blueprint_shader, "uObjectColor")
        glUniform3f(loc_oc, *color)
        loc_ld = self._get_uloc(self._blueprint_shader, "uLightDir")
        glUniform3f(loc_ld, *self._light_dir)
        loc_lc = self._get_uloc(self._blueprint_shader, "uLightColor")
        glUniform3f(loc_lc, *self._light_color)
        loc_a = self._get_uloc(self._blueprint_shader, "uAlpha")
        glUniform1f(loc_a, face_alpha)
        loc_fp = self._get_uloc(self._blueprint_shader, "uFresnelPower")
        glUniform1f(loc_fp, fresnel_power)

                                                                  
        loc_state = self._get_uloc(self._blueprint_shader, "uState")
        if loc_state != -1:
            glUniform1f(loc_state, float(state))
                                                                                   
        loc_sel = self._get_uloc(self._blueprint_shader, "uSelected")
        if loc_sel != -1:
            glUniform1f(loc_sel, 1.0 if state >= 2 else 0.0)

        if camera_position is not None:
            loc_cp = self._get_uloc(self._blueprint_shader, "uCameraPos")
            glUniform3f(loc_cp, float(camera_position[0]),
                        float(camera_position[1]), float(camera_position[2]))

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        if mesh.vao == 0 or mesh.count <= 0:
            glUseProgram(0)
            glDepthMask(_GL_TRUE)
            glEnable(GL_CULL_FACE)
            glDisable(GL_BLEND)
            return
        # Drain any stale GL errors so they don't get blamed on glDrawElements
        while glGetError() != GL_NO_ERROR:
            pass
        glBindVertexArray(mesh.vao)
        draw_mode: int = getattr(mesh, "mode", GL_TRIANGLES)
        try:
            glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        except Exception:
            # Recovery: re-upload the mesh and retry once
            glBindVertexArray(0)
            while glGetError() != GL_NO_ERROR:
                pass
            if hasattr(mesh, 'upload'):
                mesh.upload()
            glBindVertexArray(mesh.vao)
            try:
                glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT,
                               ctypes.c_void_p(0))
            except Exception:
                glBindVertexArray(0)
                glUseProgram(0)
                glDepthMask(_GL_TRUE)
                glEnable(GL_CULL_FACE)
                glDisable(GL_BLEND)
                return
        glBindVertexArray(0)
        glUseProgram(0)

        glDepthMask(_GL_TRUE)                        
        glEnable(GL_CULL_FACE)                                   

                                                                           
        glDisable(GL_BLEND)
                                                                         
        from OpenGL.GL import glEnable as _glEnable, glDisable as _glDisable
        from OpenGL.GL import GL_POLYGON_OFFSET_LINE, glPolygonOffset
        _glEnable(GL_POLYGON_OFFSET_LINE)
        glPolygonOffset(-1.0, -1.0)

        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        glUseProgram(self._shader_program)

        self._set_mat4("uModel", model)
        self._set_mat4("uView", view)
        self._set_mat4("uProjection", projection)

        loc_ld2 = self._get_uloc(self._shader_program, "uLightDir")
        glUniform3f(loc_ld2, *self._light_dir)
        loc_lc2 = self._get_uloc(self._shader_program, "uLightColor")
        glUniform3f(loc_lc2, *self._light_color)
        loc_oc2 = self._get_uloc(self._shader_program, "uObjectColor")
                                    
                                                                                          
        if state >= 3:
            wf_color = (0.6, 1.0, 0.2)                             
        elif state == 2:
            wf_color = (1.0, 0.50, 0.05)                           
        elif state == 1:
            wf_color = (1.0, 0.20, 0.15)                         
        else:
            wf_color = wire_color                               
        glUniform3f(loc_oc2, *wf_color)

        glBindVertexArray(mesh.vao)
        try:
            glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        except Exception:
            pass  # wireframe pass is cosmetic — safe to skip on error
        glBindVertexArray(0)

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glPolygonOffset(0.0, 0.0)
        _glDisable(GL_POLYGON_OFFSET_LINE)
        glUseProgram(0)

                                                                           
        if hasattr(mesh, 'vertices'):
            self.render_vertex_highlights(
                mesh, model, view, projection,
                selected_index=None,
                default_color=vertex_color,
                point_size=vertex_point_size,
            )

                                                                          
                                        
                                                                          

    def render_ghost_mesh(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        object_color: tuple[float, float, float] = (0.4, 0.9, 0.5),
        alpha: float = 0.3,
    ) -> None:
        """Draw a translucent mesh for extrusion/topology previews.

        Uses ``GL_BLEND`` with standard alpha compositing.  Depth writes
        are left enabled so that the ghost still interacts correctly with
        opaque geometry drawn *after* it — call this before rendering
        solid meshes that should occlude the ghost, or after them for a
        "hologram" effect.

        Parameters
        ----------
        mesh :
            Any object satisfying the ``Mesh`` protocol.
        model, view, projection :
            Standard transform matrices.
        object_color :
            Base albedo tint (default: light green).
        alpha :
            Opacity in ``[0, 1]``.  ``0`` = invisible, ``1`` = opaque.
        """
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glUseProgram(self._ghost_shader)

                  
        for name, mat in (("uModel", model), ("uView", view), ("uProjection", projection)):
            loc = self._get_uloc(self._ghost_shader, name)
            if loc != -1:
                glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

                  
        loc_ld = self._get_uloc(self._ghost_shader, "uLightDir")
        glUniform3f(loc_ld, *self._light_dir)
        loc_lc = self._get_uloc(self._ghost_shader, "uLightColor")
        glUniform3f(loc_lc, *self._light_color)

                        
        loc_oc = self._get_uloc(self._ghost_shader, "uObjectColor")
        glUniform3f(loc_oc, *object_color)
        loc_a = self._get_uloc(self._ghost_shader, "uAlpha")
        glUniform1f(loc_a, alpha)

        glBindVertexArray(mesh.vao)
        draw_mode: int = getattr(mesh, "mode", GL_TRIANGLES)
        glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)

        glUseProgram(0)
        glDisable(GL_BLEND)

                                                                          
                                             
                                                                          

    def render_vertex_highlights(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        selected_index: int | None = None,
        *,
        default_color: tuple[float, float, float] = (0.85, 0.85, 0.85),
        selected_color: tuple[float, float, float] = (1.0, 0.1, 0.1),
        point_size: float = 8.0,
    ) -> None:
        """Render every vertex of *mesh* as a 3-D point sprite.

        The vertex at *selected_index* is drawn in *selected_color*
        (bright red by default) while all others use *default_color*.

        Parameters
        ----------
        mesh :
            Must expose ``vertices`` — an ``(N, 3)`` float32 array.
        model, view, projection :
            The same transform matrices used for ``render_mesh``.
        selected_index :
            Vertex to highlight.  ``None`` → all points use *default_color*.
        default_color :
            RGB [0-1] for non-selected vertices.
        selected_color :
            RGB [0-1] for the selected vertex.
        point_size :
            On-screen size in pixels for each point sprite.
        """
        verts: np.ndarray = mesh.vertices          
        n: int = len(verts)

                                                         
        colors = np.tile(
            np.array(default_color, dtype=np.float32), (n, 1),
        )          
        if selected_index is not None and 0 <= selected_index < n:
            colors[selected_index] = selected_color

        data: np.ndarray = np.hstack([verts, colors]).astype(np.float32)          

                                                            
        glBindVertexArray(self._vh_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._vh_vbo)
        if n != self._vh_vert_count:
                        
            glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_DYNAMIC_DRAW)
            self._vh_vert_count = n
        else:
            glBufferSubData(GL_ARRAY_BUFFER, 0, data.nbytes, data)

        glEnable(GL_PROGRAM_POINT_SIZE)
        glUseProgram(self._vh_shader)

                  
        loc_m = self._get_uloc(self._vh_shader, "uModel")
        if loc_m != -1:
            glUniformMatrix4fv(loc_m, 1, GL_TRUE, model)
        loc_v = self._get_uloc(self._vh_shader, "uView")
        if loc_v != -1:
            glUniformMatrix4fv(loc_v, 1, GL_TRUE, view)
        loc_p = self._get_uloc(self._vh_shader, "uProjection")
        if loc_p != -1:
            glUniformMatrix4fv(loc_p, 1, GL_TRUE, projection)
        loc_ps = self._get_uloc(self._vh_shader, "uPointSize")
        if loc_ps != -1:
            glUniform1f(loc_ps, point_size)

        glDrawArrays(GL_POINTS, 0, n)

        glBindVertexArray(0)
        glUseProgram(0)
        glDisable(GL_PROGRAM_POINT_SIZE)

                                                                          
                            
                                                                          

    def set_light_direction(self, x: float, y: float, z: float) -> None:
        self._light_dir = (x, y, z)

    def set_light_color(self, r: float, g: float, b: float) -> None:
        self._light_color = (r, g, b)

    def set_default_object_color(self, r: float, g: float, b: float) -> None:
        self._object_color = (r, g, b)

                                                                          
                                                 
                                                                          

    def _init_background_quad(self) -> None:
        """Create the shader, VAO, VBO and texture used for the BG video."""
        self._bg_shader = self._build_shader_program(_BG_VERT_SRC, _BG_FRAG_SRC)

        # UV quad with V-axis flipped: V=1 at bottom, V=0 at top.
        # This matches the top-left origin of OpenCV images and eliminates
        # the costly per-frame cv2.flip(frame, 0) that was previously needed.
        quad = np.array([
            #  x      y     u    v
            -1.0, -1.0,  0.0,  1.0,
            +1.0, -1.0,  1.0,  1.0,
            -1.0, +1.0,  0.0,  0.0,
            +1.0, +1.0,  1.0,  0.0,
        ], dtype=np.float32)

        self._bg_vao = int(glGenVertexArrays(1))
        self._bg_vbo = int(glGenBuffers(1))

        glBindVertexArray(self._bg_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._bg_vbo)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)

        stride = 4 * 4                      
        glVertexAttribPointer(0, 2, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, False, stride, ctypes.c_void_p(2 * 4))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)

                                                               
        self._bg_tex = int(glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, self._bg_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)

    def _release_background_quad(self) -> None:
        if self._bg_tex:
            glDeleteTextures(1, [self._bg_tex])
            self._bg_tex = 0
        if self._bg_vbo:
            glDeleteBuffers(1, [self._bg_vbo])
            self._bg_vbo = 0
        if self._bg_vao:
            glDeleteVertexArrays(1, [self._bg_vao])
            self._bg_vao = 0
        if self._bg_shader:
            glDeleteProgram(self._bg_shader)
            self._bg_shader = 0
        self._bg_tex_allocated = False

                                                                          
                                                          
                                                                          

    def _init_vertex_highlight_buffers(self) -> None:
        """Create a VAO + dynamic VBO for vertex highlight points."""
        self._vh_vao = int(glGenVertexArrays(1))
        self._vh_vbo = int(glGenBuffers(1))

        glBindVertexArray(self._vh_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._vh_vbo)

        stride = 6 * 4                                

                                     
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)

                                  
        glVertexAttribPointer(1, 3, GL_FLOAT, False, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)
        self._vh_vert_count = 0

    def _release_vertex_highlight_buffers(self) -> None:
        if self._vh_vbo:
            glDeleteBuffers(1, [self._vh_vbo])
            self._vh_vbo = 0
        if self._vh_vao:
            glDeleteVertexArrays(1, [self._vh_vao])
            self._vh_vao = 0
        if self._vh_shader:
            glDeleteProgram(self._vh_shader)
            self._vh_shader = 0
        self._vh_vert_count = 0

                                                                          
                                   
                                                                          

    @staticmethod
    def _compile_shader(source: str, shader_type: int) -> int:
        shader: int = glCreateShader(shader_type)
        glShaderSource(shader, source)
        glCompileShader(shader)
        if glGetShaderiv(shader, GL_COMPILE_STATUS) == GL_FALSE:
            info = glGetShaderInfoLog(shader).decode("utf-8")
            glDeleteShader(shader)
            kind = "VERTEX" if shader_type == GL_VERTEX_SHADER else "FRAGMENT"
            raise RuntimeError(f"{kind} shader compilation failed:\n{info}")
        return shader

    @classmethod
    def _build_shader_program(cls, vert_src: str, frag_src: str) -> int:
        vert = cls._compile_shader(vert_src, GL_VERTEX_SHADER)
        frag = cls._compile_shader(frag_src, GL_FRAGMENT_SHADER)
        program: int = glCreateProgram()
        glAttachShader(program, vert)
        glAttachShader(program, frag)
        glLinkProgram(program)
        if glGetProgramiv(program, GL_LINK_STATUS) == GL_FALSE:
            info = glGetProgramInfoLog(program).decode("utf-8")
            glDeleteProgram(program)
            raise RuntimeError(f"Shader program link failed:\n{info}")
        glDeleteShader(vert)
        glDeleteShader(frag)
        return program

                                                                          
                                       
                                                                          

    def _set_mat4(self, name: str, mat: np.ndarray) -> None:
        loc: int = self._get_uloc(self._shader_program, name)
        if loc != -1:
            glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

    def _get_uloc(self, program: int, name: str) -> int:
        """Cached ``glGetUniformLocation``. Result is cached per (program, name)."""
        key = (program, name)
        loc = self._uloc_cache.get(key)
        if loc is None:
            loc = glGetUniformLocation(program, name)
            self._uloc_cache[key] = loc
        return loc

                                                                          
                               
                                                                          

    @staticmethod
    def _framebuffer_resize_cb(_window: Any, width: int, height: int) -> None:
        glViewport(0, 0, width, height)

                                                                          
                   
                                                                          

    def _render_mesh_pbr(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        object_color: tuple[float, float, float] | None = None,
        camera_position: np.ndarray | None = None,
        metallic: float = 0.3,
        roughness: float = 0.35,
        saturation: float = 1.5,
        bloom_intensity: float = 0.6,
    ) -> None:
        """Draw a mesh with PBR-like materials (Blinn-Phong + metallic)."""
        glUseProgram(self._pbr_shader)

        for name, mat in (("uModel", model), ("uView", view), ("uProjection", projection)):
            loc = self._get_uloc(self._pbr_shader, name)
            if loc != -1:
                glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

        color: tuple[float, float, float] = object_color or self._object_color
        loc_oc = self._get_uloc(self._pbr_shader, "uObjectColor")
        glUniform3f(loc_oc, *color)

        loc_ld = self._get_uloc(self._pbr_shader, "uLightDir")
        glUniform3f(loc_ld, *self._light_dir)
        loc_lc = self._get_uloc(self._pbr_shader, "uLightColor")
        glUniform3f(loc_lc, *self._light_color)

        if camera_position is not None:
            loc_cp = self._get_uloc(self._pbr_shader, "uCameraPos")
            glUniform3f(loc_cp, float(camera_position[0]),
                        float(camera_position[1]), float(camera_position[2]))

                             
        loc = self._get_uloc(self._pbr_shader, "uMetallic")
        if loc != -1: glUniform1f(loc, metallic)
        loc = self._get_uloc(self._pbr_shader, "uRoughness")
        if loc != -1: glUniform1f(loc, roughness)
        loc = self._get_uloc(self._pbr_shader, "uSaturation")
        if loc != -1: glUniform1f(loc, saturation)
        loc = self._get_uloc(self._pbr_shader, "uBloomIntensity")
        if loc != -1: glUniform1f(loc, bloom_intensity)

                             
        loc = self._get_uloc(self._pbr_shader, "uAmbientTop")
        if loc != -1: glUniform3f(loc, 0.5, 0.6, 0.8)            
        loc = self._get_uloc(self._pbr_shader, "uAmbientBottom")
        if loc != -1: glUniform3f(loc, 0.15, 0.12, 0.1)               

        glBindVertexArray(mesh.vao)
        draw_mode: int = getattr(mesh, "mode", GL_TRIANGLES)
        glDrawElements(draw_mode, mesh.count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)
        glUseProgram(0)

                                                                          
                                               
                                                                          

    def _init_holo_buffers(self) -> None:
        """Allocate VAOs/VBOs for holographic hand lines and joints."""
        stride = 6 * 4                                

               
        self._holo_line_vao = int(glGenVertexArrays(1))
        self._holo_line_vbo = int(glGenBuffers(1))
        glBindVertexArray(self._holo_line_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._holo_line_vbo)
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, False, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)

                
        self._holo_joint_vao = int(glGenVertexArrays(1))
        self._holo_joint_vbo = int(glGenBuffers(1))
        glBindVertexArray(self._holo_joint_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._holo_joint_vbo)
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, False, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)

    def _release_holo_buffers(self) -> None:
        for vbo in (self._holo_line_vbo, self._holo_joint_vbo):
            if vbo: glDeleteBuffers(1, [vbo])
        for vao in (self._holo_line_vao, self._holo_joint_vao):
            if vao: glDeleteVertexArrays(1, [vao])
        self._holo_line_vbo = 0
        self._holo_joint_vbo = 0
        self._holo_line_vao = 0
        self._holo_joint_vao = 0

    def render_holographic_hand(
        self,
        line_data: np.ndarray | None,
        joint_data: np.ndarray | None,
        view: np.ndarray,
        projection: np.ndarray,
        glow_pulse: float = 0.5,
        joint_size: float = 10.0,
    ) -> None:
        """Render a holographic hand skeleton in 3-D space.

        Parameters
        ----------
        line_data :
            ``(N*2, 6)`` float32 array of [x, y, z, r, g, b] per line vertex.
        joint_data :
            ``(21, 6)`` float32 array of [x, y, z, r, g, b] per joint.
        """
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_DEPTH_TEST)

                       
        if line_data is not None and len(line_data) > 0:
            n_line_verts = len(line_data)
            flat = line_data.astype(np.float32)

            glBindVertexArray(self._holo_line_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self._holo_line_vbo)
            if n_line_verts != self._holo_line_count:
                glBufferData(GL_ARRAY_BUFFER, flat.nbytes, flat, GL_DYNAMIC_DRAW)
                self._holo_line_count = n_line_verts
            else:
                glBufferSubData(GL_ARRAY_BUFFER, 0, flat.nbytes, flat)

            glUseProgram(self._holo_line_shader)
            loc_v = self._get_uloc(self._holo_line_shader, "uView")
            if loc_v != -1: glUniformMatrix4fv(loc_v, 1, GL_TRUE, view)
            loc_p = self._get_uloc(self._holo_line_shader, "uProjection")
            if loc_p != -1: glUniformMatrix4fv(loc_p, 1, GL_TRUE, projection)
            loc_g = self._get_uloc(self._holo_line_shader, "uGlowPulse")
            if loc_g != -1: glUniform1f(loc_g, glow_pulse)

                                                                
            from OpenGL.GL import glLineWidth
            glLineWidth(2.5)
            glDrawArrays(GL_LINES, 0, n_line_verts)
            glLineWidth(1.0)

            glBindVertexArray(0)
            glUseProgram(0)

                        
        if joint_data is not None and len(joint_data) > 0:
            n_joints = len(joint_data)
            flat = joint_data.astype(np.float32)

            glBindVertexArray(self._holo_joint_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self._holo_joint_vbo)
            if n_joints != self._holo_joint_count:
                glBufferData(GL_ARRAY_BUFFER, flat.nbytes, flat, GL_DYNAMIC_DRAW)
                self._holo_joint_count = n_joints
            else:
                glBufferSubData(GL_ARRAY_BUFFER, 0, flat.nbytes, flat)

            glEnable(GL_PROGRAM_POINT_SIZE)
            glUseProgram(self._holo_joint_shader)
            loc_v = self._get_uloc(self._holo_joint_shader, "uView")
            if loc_v != -1: glUniformMatrix4fv(loc_v, 1, GL_TRUE, view)
            loc_p = self._get_uloc(self._holo_joint_shader, "uProjection")
            if loc_p != -1: glUniformMatrix4fv(loc_p, 1, GL_TRUE, projection)
            loc_g = self._get_uloc(self._holo_joint_shader, "uGlowPulse")
            if loc_g != -1: glUniform1f(loc_g, glow_pulse)
            loc_ps = self._get_uloc(self._holo_joint_shader, "uPointSize")
            if loc_ps != -1: glUniform1f(loc_ps, joint_size)

            glDrawArrays(GL_POINTS, 0, n_joints)

            glBindVertexArray(0)
            glUseProgram(0)
            glDisable(GL_PROGRAM_POINT_SIZE)

        glEnable(GL_DEPTH_TEST)
        glDisable(GL_BLEND)

                                                                          
                               
                                                                          

    def _init_particle_buffers(self) -> None:
        """Allocate VAO/VBO for particle point sprites."""
        self._particle_vao = int(glGenVertexArrays(1))
        self._particle_vbo = int(glGenBuffers(1))

        glBindVertexArray(self._particle_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._particle_vbo)

                                                           
                                                 
        stride = 6 * 4
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, False, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)

    def _release_particle_buffers(self) -> None:
        if self._particle_vbo:
            glDeleteBuffers(1, [self._particle_vbo])
            self._particle_vbo = 0
        if self._particle_vao:
            glDeleteVertexArrays(1, [self._particle_vao])
            self._particle_vao = 0

    def render_particles(
        self,
        render_data: np.ndarray | None,
        view: np.ndarray,
        projection: np.ndarray,
        point_size: float = 6.0,
    ) -> None:
        """Render particles as additive point sprites.

        Parameters
        ----------
        render_data :
            ``(N, 7)`` float32 from ``ParticleSystem.get_render_data()``.
            Columns: [x, y, z, r, g, b, size].
        """
        if render_data is None or len(render_data) == 0:
            return

        n = len(render_data)
                                                                     
        data = render_data[:, :6].astype(np.float32)
        avg_size = float(np.mean(render_data[:, 6])) if render_data.shape[1] > 6 else point_size

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)                              
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_PROGRAM_POINT_SIZE)

        glBindVertexArray(self._particle_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._particle_vbo)

        if n != self._particle_count:
            glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_DYNAMIC_DRAW)
            self._particle_count = n
        else:
            glBufferSubData(GL_ARRAY_BUFFER, 0, data.nbytes, data)

                                                                               
        glUseProgram(self._vh_shader)
        ident = np.eye(4, dtype=np.float32)
        loc_m = self._get_uloc(self._vh_shader, "uModel")
        if loc_m != -1: glUniformMatrix4fv(loc_m, 1, GL_TRUE, ident)
        loc_v = self._get_uloc(self._vh_shader, "uView")
        if loc_v != -1: glUniformMatrix4fv(loc_v, 1, GL_TRUE, view)
        loc_p = self._get_uloc(self._vh_shader, "uProjection")
        if loc_p != -1: glUniformMatrix4fv(loc_p, 1, GL_TRUE, projection)
        loc_ps = self._get_uloc(self._vh_shader, "uPointSize")
                                                
                                    
                                                                          

    def render_snap_highlight(
        self,
        mesh: Any,
        model: np.ndarray,
        view: np.ndarray,
        projection: np.ndarray,
        highlight_color: tuple[float, float, float] = (0.3, 0.9, 1.0),
        alpha: float = 0.25,
        pulse: float = 0.5,
    ) -> None:
        """Render a pulsing ghost highlight showing where an object will snap.

        Creates a subtle "ghosting" effect on the target face.
        """
        actual_alpha = alpha * (0.5 + 0.5 * pulse)
        self.render_ghost_mesh(
            mesh, model, view, projection,
            object_color=highlight_color,
            alpha=actual_alpha,
        )

                                                                          
                             
                                                                          

    def __enter__(self) -> Renderer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()

    def __repr__(self) -> str:
        state = "running" if self._window else "stopped"
        return f"Renderer({self._width}x{self._height}, state={state!r})"