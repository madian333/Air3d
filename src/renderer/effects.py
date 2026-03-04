"""
Premium visual effects — PBR materials, bloom/glow, holographic hands, and particles.

This module provides a ``VisualEffects`` class that owns additional shader
programs and framebuffer objects for compositing post-process effects on
top of the base renderer's output.

Features
--------
* **PBR Materials** — Blinn-Phong with metallic/roughness approximation,
  high colour saturation, and specular highlights.
* **Bloom / Glow** — Bright-pass extraction + two-pass Gaussian blur +
  additive composite gives objects glowing edges.
* **Holographic Hand Skeleton** — Thin neon lines and glowing joints
  rendered in 3-D space (not just 2-D overlay).
* **Snap Pulse** — Quick scale-flash on snap confirmation.
* **Split Particles** — Burst of small fragments at the separation point.

All shader sources are embedded as string constants.  GPU resources are
allocated lazily on first use and released in ``shutdown()``.
"""

from __future__ import annotations

import ctypes
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from OpenGL.GL import (
        GL_ARRAY_BUFFER,
        GL_BLEND,
        GL_COLOR_BUFFER_BIT,
        GL_COMPILE_STATUS,
        GL_DEPTH_BUFFER_BIT,
        GL_DEPTH_TEST,
        GL_FALSE,
        GL_FLOAT,
        GL_FRAGMENT_SHADER,
        GL_FRONT_AND_BACK,
        GL_FILL,
        GL_LINEAR,
        GL_LINE,
        GL_LINES,
        GL_LINK_STATUS,
        GL_ONE,
        GL_ONE_MINUS_SRC_ALPHA,
        GL_POINTS,
        GL_PROGRAM_POINT_SIZE,
        GL_RGB,
        GL_SRC_ALPHA,
        GL_STATIC_DRAW,
        GL_DYNAMIC_DRAW,
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_TEXTURE_MIN_FILTER,
        GL_TRIANGLES,
        GL_TRUE,
        GL_UNSIGNED_BYTE,
        GL_UNSIGNED_INT,
        GL_VERTEX_SHADER,
        glActiveTexture,
        glAttachShader,
        glBindBuffer,
        glBindTexture,
        glBindVertexArray,
        glBlendFunc,
        glBufferData,
        glBufferSubData,
        glClear,
        glClearColor,
        glCompileShader,
        glCreateProgram,
        glCreateShader,
        glDeleteBuffers,
        glDeleteProgram,
        glDeleteShader,
        glDeleteVertexArrays,
        glDisable,
        glDrawArrays,
        glDrawElements,
        glEnable,
        glEnableVertexAttribArray,
        glGenBuffers,
        glGenVertexArrays,
        glGetProgramInfoLog,
        glGetProgramiv,
        glGetShaderInfoLog,
        glGetShaderiv,
        glGetUniformLocation,
        glLinkProgram,
        glPolygonMode,
        glShaderSource,
        glUniform1f,
        glUniform1i,
        glUniform3f,
        glUniformMatrix4fv,
        glUseProgram,
        glVertexAttribPointer,
        GL_TEXTURE0,
    )
    _GL_AVAILABLE = True
except ImportError:
    _GL_AVAILABLE = False


                                                                          
                    
                                                                          

PBR_VERTEX_SRC: str = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vFragPos;
out vec3 vNormal;
out vec3 vWorldPos;

void main()
{
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vFragPos      = worldPos.xyz;
    vWorldPos     = worldPos.xyz;
    vNormal       = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position   = uProjection * uView * worldPos;
}
"""

PBR_FRAGMENT_SRC: str = """
#version 330 core

in  vec3 vFragPos;
in  vec3 vNormal;
in  vec3 vWorldPos;
out vec4 FragColor;

uniform vec3  uLightDir;
uniform vec3  uLightColor;
uniform vec3  uObjectColor;
uniform vec3  uCameraPos;
uniform float uMetallic;     // 0 = dielectric, 1 = metal
uniform float uRoughness;    // 0 = mirror, 1 = matte
uniform float uSaturation;   // colour saturation boost
uniform float uBloomIntensity;  // how much bloom-eligible brightness

// Simple environment approximation
uniform vec3  uAmbientTop;    // sky colour
uniform vec3  uAmbientBottom; // ground colour

void main()
{
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCameraPos - vWorldPos);
    vec3 L = normalize(uLightDir);
    vec3 H = normalize(L + V);

    // Boosted saturation on base colour
    float grey = dot(uObjectColor, vec3(0.299, 0.587, 0.114));
    vec3 saturated = mix(vec3(grey), uObjectColor, uSaturation);

    // Ambient: hemisphere gradient (sky/ground)
    float hemi = 0.5 + 0.5 * N.y;
    vec3 ambient = mix(uAmbientBottom, uAmbientTop, hemi) * 0.25;

    // Diffuse
    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = NdotL * uLightColor * saturated;

    // Specular (Blinn-Phong with roughness)
    float shininess = mix(256.0, 8.0, uRoughness);
    float NdotH = max(dot(N, H), 0.0);
    float spec = pow(NdotH, shininess);

    // Metallic: specular colour = base colour for metals, white for dielectrics
    vec3 specColor = mix(vec3(0.04), saturated, uMetallic);
    vec3 specular = spec * uLightColor * specColor * (1.0 - uRoughness * 0.5);

    // Fresnel rim (subtle glass-like edge highlight)
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 rim = fresnel * uLightColor * 0.15 * (1.0 + uMetallic);

    // Environment reflection hint (metallic surfaces)
    vec3 R = reflect(-V, N);
    float envBright = max(0.0, R.y * 0.5 + 0.5);
    vec3 envReflect = mix(uAmbientBottom, uAmbientTop, envBright) * uMetallic * 0.3;

    vec3 result = ambient + diffuse + specular + rim + envReflect;

    // Bloom-eligible: brighter areas emit more
    float brightness = dot(result, vec3(0.2126, 0.7152, 0.0722));
    float bloomFactor = smoothstep(0.7, 1.2, brightness) * uBloomIntensity;
    result += result * bloomFactor * 0.3;

    // Tone mapping (simple Reinhard)
    result = result / (result + vec3(1.0));

    // Gamma correction
    result = pow(result, vec3(1.0 / 2.2));

    FragColor = vec4(result, 1.0);
}
"""

                                                                          
                                             
                                                                          

HOLO_LINE_VERT_SRC: str = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;

uniform mat4 uView;
uniform mat4 uProjection;
uniform float uGlowPulse;  // 0-1 pulsing factor

out vec3 vColor;
out float vPulse;

void main()
{
    vColor  = aColor;
    vPulse  = uGlowPulse;
    gl_Position = uProjection * uView * vec4(aPos, 1.0);
}
"""

HOLO_LINE_FRAG_SRC: str = """
#version 330 core

in  vec3  vColor;
in  float vPulse;
out vec4  FragColor;

void main()
{
    // Pulsing glow intensity
    float glow = 0.7 + 0.3 * vPulse;
    vec3 color = vColor * glow;

    // Additive bloom-like brightness
    float brightness = max(color.r, max(color.g, color.b));
    color += color * smoothstep(0.5, 1.0, brightness) * 0.4;

    FragColor = vec4(color, 0.85);
}
"""

                                                                          
                                                          
                                                                          

HOLO_JOINT_VERT_SRC: str = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;

uniform mat4  uView;
uniform mat4  uProjection;
uniform float uPointSize;
uniform float uGlowPulse;

out vec3  vColor;
out float vPulse;

void main()
{
    vColor      = aColor;
    vPulse      = uGlowPulse;
    gl_PointSize = uPointSize;
    gl_Position  = uProjection * uView * vec4(aPos, 1.0);
}
"""

HOLO_JOINT_FRAG_SRC: str = """
#version 330 core

in  vec3  vColor;
in  float vPulse;
out vec4  FragColor;

void main()
{
    // Circular point with soft edge glow
    vec2 coord = gl_PointCoord - vec2(0.5);
    float dist = length(coord);
    if (dist > 0.5) discard;

    // Soft radial gradient
    float alpha = 1.0 - smoothstep(0.2, 0.5, dist);
    float glow = 0.8 + 0.2 * vPulse;

    vec3 color = vColor * glow;
    // Inner core is brighter
    color += vec3(0.3) * (1.0 - smoothstep(0.0, 0.15, dist));

    FragColor = vec4(color, alpha * 0.9);
}
"""


                                                                          
                                   
                                                                          

@dataclass
class Particle:
    """A single particle in a burst effect."""
    position: np.ndarray                       
    velocity: np.ndarray                           
    color: np.ndarray                        
    life: float = 1.0                                    
    max_life: float = 1.0
    size: float = 6.0


class ParticleSystem:
    """Simple particle burst system for split/snap effects.

    Particles are CPU-simulated and rendered as point sprites.
    """

    def __init__(self, max_particles: int = 200) -> None:
        self.max_particles = max_particles
        self.particles: List[Particle] = []

    def emit_burst(
        self,
        origin: np.ndarray,
        count: int = 40,
        speed: float = 3.0,
        life: float = 0.8,
        color: Optional[np.ndarray] = None,
        size: float = 6.0,
    ) -> None:
        """Emit a burst of particles from a point."""
        for _ in range(count):
                                               
            theta = random.uniform(0, 2 * math.pi)
            phi = random.uniform(-math.pi / 2, math.pi / 2)
            dx = math.cos(phi) * math.cos(theta)
            dy = math.cos(phi) * math.sin(theta)
            dz = math.sin(phi)
            vel = np.array([dx, dy, dz], dtype=np.float32) * speed * random.uniform(0.3, 1.0)

            c = color if color is not None else np.array([
                random.uniform(0.5, 1.0),
                random.uniform(0.3, 0.8),
                random.uniform(0.1, 0.5),
            ], dtype=np.float32)

            p_life = life * random.uniform(0.5, 1.0)
            p = Particle(
                position=origin.copy(),
                velocity=vel,
                color=c.copy(),
                life=p_life,
                max_life=p_life,
                size=size * random.uniform(0.5, 1.5),
            )
            self.particles.append(p)

                     
        if len(self.particles) > self.max_particles:
            self.particles = self.particles[-self.max_particles:]

    def emit_split_burst(
        self,
        origin: np.ndarray,
        direction: Optional[np.ndarray] = None,
    ) -> None:
        """Emit a "fragmenting" particle burst for split operations.

        Uses vibrant neon colours and higher speed for impactful feel.
        """
        neon_colors = [
            np.array([1.0, 0.2, 0.4], dtype=np.float32),             
            np.array([0.3, 1.0, 0.5], dtype=np.float32),               
            np.array([0.2, 0.6, 1.0], dtype=np.float32),                  
            np.array([1.0, 0.8, 0.1], dtype=np.float32),                
            np.array([0.8, 0.3, 1.0], dtype=np.float32),           
        ]
        for _ in range(60):
            theta = random.uniform(0, 2 * math.pi)
            phi = random.uniform(-math.pi / 3, math.pi / 3)
            dx = math.cos(phi) * math.cos(theta)
            dy = math.cos(phi) * math.sin(theta)
            dz = math.sin(phi)
            vel = np.array([dx, dy, dz], dtype=np.float32)
            if direction is not None:
                vel += direction * 0.5
            vel *= random.uniform(2.0, 5.0)

            c = random.choice(neon_colors)
            p_life = random.uniform(0.4, 1.2)
            self.particles.append(Particle(
                position=origin.copy(),
                velocity=vel,
                color=c.copy(),
                life=p_life,
                max_life=p_life,
                size=random.uniform(3.0, 8.0),
            ))

        if len(self.particles) > self.max_particles:
            self.particles = self.particles[-self.max_particles:]

    def emit_snap_pulse(self, origin: np.ndarray) -> None:
        """Emit a subtle radial pulse for snap confirmation."""
        for _ in range(20):
            theta = random.uniform(0, 2 * math.pi)
            dx = math.cos(theta)
            dz = math.sin(theta)
            vel = np.array([dx, 0, dz], dtype=np.float32) * random.uniform(1.0, 2.5)
            c = np.array([0.3, 0.9, 1.0], dtype=np.float32)        
            p_life = random.uniform(0.2, 0.5)
            self.particles.append(Particle(
                position=origin.copy(),
                velocity=vel,
                color=c,
                life=p_life,
                max_life=p_life,
                size=random.uniform(3.0, 6.0),
            ))

    def update(self, dt: float) -> None:
        """Advance all particles by dt seconds."""
        alive: List[Particle] = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.position = p.position + p.velocity * dt
                     
            p.velocity[1] -= 2.0 * dt
                  
            p.velocity *= max(0.0, 1.0 - 1.5 * dt)
            alive.append(p)
        self.particles = alive

    @property
    def active(self) -> bool:
        return len(self.particles) > 0

    def get_render_data(self) -> Optional[np.ndarray]:
        """Return interleaved (N, 7) array: [x, y, z, r, g, b, size] for GPU upload."""
        if not self.particles:
            return None
        data = np.zeros((len(self.particles), 7), dtype=np.float32)
        for i, p in enumerate(self.particles):
            t = p.life / p.max_life if p.max_life > 0 else 0
            data[i, 0:3] = p.position
            data[i, 3:6] = p.color * t            
            data[i, 6] = p.size * t          
        return data


                                                                          
                               
                                                                          

                                     
_HAND_BONES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

                                                                      
_FINGER_COLORS = [
    np.array([0.0, 0.9, 1.0], dtype=np.float32),                 
    np.array([0.2, 1.0, 0.5], dtype=np.float32),                  
    np.array([0.4, 0.6, 1.0], dtype=np.float32),                  
    np.array([0.8, 0.4, 1.0], dtype=np.float32),                  
    np.array([1.0, 0.3, 0.6], dtype=np.float32),                 
]

                              
_LM_TO_FINGER = {
    0: 0,                     
    1: 0, 2: 0, 3: 0, 4: 0,             
    5: 1, 6: 1, 7: 1, 8: 1,             
    9: 2, 10: 2, 11: 2, 12: 2,           
    13: 3, 14: 3, 15: 3, 16: 3,        
    17: 4, 18: 4, 19: 4, 20: 4,         
}

                                                                
_PALM_CONNECTIONS = [(5, 9), (9, 13), (13, 17)]


def build_hand_skeleton_data(
    landmarks: list,
    color_override: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Build GPU-ready data for holographic hand skeleton rendering.

    Parameters
    ----------
    landmarks :
        21-element list of Landmark objects (must have gl_x, gl_y, gl_z).
    color_override :
        If given, use this colour for all bones/joints.

    Returns
    -------
    line_data :
        ``(N*2, 6)`` interleaved ``[x, y, z, r, g, b]`` for line segments.
    joint_data :
        ``(21, 6)`` interleaved ``[x, y, z, r, g, b]`` for joint points.
    """
    if landmarks is None or len(landmarks) < 21:
        return None, None

                                                                 
    positions = np.zeros((21, 3), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        positions[i] = [lm.gl_x * 3.0, lm.gl_y * 2.5, 0.0]

                   
    joint_data = np.zeros((21, 6), dtype=np.float32)
    for i in range(21):
        joint_data[i, 0:3] = positions[i]
        if color_override is not None:
            joint_data[i, 3:6] = color_override
        else:
            finger = _LM_TO_FINGER.get(i, 0)
            joint_data[i, 3:6] = _FINGER_COLORS[finger]

                   
    line_data = np.zeros((len(_HAND_BONES) * 2, 6), dtype=np.float32)
    for bi, (a, b) in enumerate(_HAND_BONES):
                                     
        if color_override is not None:
            c = color_override
        else:
            fa = _LM_TO_FINGER.get(a, 0)
            fb = _LM_TO_FINGER.get(b, 0)
            c = (_FINGER_COLORS[fa] + _FINGER_COLORS[fb]) * 0.5

        line_data[bi * 2, 0:3] = positions[a]
        line_data[bi * 2, 3:6] = c
        line_data[bi * 2 + 1, 0:3] = positions[b]
        line_data[bi * 2 + 1, 3:6] = c

    return line_data, joint_data


                                                                          
                                
                                                                          

SPLIT_MODE_COLORS: List[Tuple[float, float, float]] = [
    (1.0, 0.15, 0.4),              
    (0.2, 1.0, 0.4),                 
    (0.15, 0.5, 1.0),                   
    (1.0, 0.85, 0.1),                 
    (0.75, 0.2, 1.0),            
    (1.0, 0.5, 0.1),             
    (0.1, 1.0, 0.9),                
    (1.0, 0.3, 0.7),              
]


def get_split_mode_color(component_idx: int) -> Tuple[float, float, float]:
    """Return a high-contrast neon colour for the given component index."""
    return SPLIT_MODE_COLORS[component_idx % len(SPLIT_MODE_COLORS)]


                                                                          
                                                    
                                                                          

def draw_holographic_hand(
    frame: np.ndarray,
    landmarks: list,
    glow_phase: float = 0.0,
    color_base: Tuple[int, int, int] = (255, 200, 50),
    thickness: int = 2,
) -> None:
    """Draw a holographic hand skeleton on the 2-D frame.

    Uses thin glowing lines with per-finger colour coding and bright
    joint dots to create a high-tech visual.

    Parameters
    ----------
    frame :
        BGR image to draw on.
    landmarks :
        21-element landmark list with .px, .py attributes.
    glow_phase :
        0-1 pulsing phase for glow intensity animation.
    """
    if landmarks is None or len(landmarks) < 21:
        return

    h, w = frame.shape[:2]

                                              
    finger_bgr = [
        (255, 230, 0),                  
        (100, 255, 50),                  
        (255, 150, 100),                 
        (255, 100, 200),                 
        (150, 80, 255),                 
    ]

    pulse = 0.7 + 0.3 * glow_phase

                                 
    for a, b in _HAND_BONES:
        fa = _LM_TO_FINGER.get(a, 0)
        fb = _LM_TO_FINGER.get(b, 0)
        ca = finger_bgr[fa]
        cb = finger_bgr[fb]
                        
        c = tuple(int((ca[i] + cb[i]) / 2 * pulse) for i in range(3))

        p1 = (landmarks[a].px, landmarks[a].py)
        p2 = (landmarks[b].px, landmarks[b].py)

                                    
        glow_c = tuple(int(v * 0.3) for v in c)
        cv2.line(frame, p1, p2, glow_c, thickness + 4, cv2.LINE_AA)
                                  
        cv2.line(frame, p1, p2, c, thickness, cv2.LINE_AA)

                           
    for i in range(21):
        finger = _LM_TO_FINGER.get(i, 0)
        c = finger_bgr[finger]
        c_pulse = tuple(int(v * pulse) for v in c)

        pt = (landmarks[i].px, landmarks[i].py)

                    
        cv2.circle(frame, pt, 7, tuple(int(v * 0.25) for v in c), -1, cv2.LINE_AA)
                  
        cv2.circle(frame, pt, 4, c_pulse, -1, cv2.LINE_AA)
                                                                
        if i in (4, 8, 12, 16, 20):
            cv2.circle(frame, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)
