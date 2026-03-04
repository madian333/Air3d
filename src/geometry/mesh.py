import ctypes
from typing import Optional
import numpy as np
from OpenGL.GL import *

class Mesh:
    def __init__(self, vertices, faces, normals=None):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.faces = np.asarray(faces, dtype=np.uint32)
        self.normals = np.asarray(normals) if normals is not None else np.zeros_like(self.vertices)
        self.vao, self._vbo, self._ebo = 0, 0, 0
        self.count = self.faces.size

    def compute_normals(self):
        norms = np.zeros_like(self.vertices, dtype=np.float64)
        v0, v1, v2 = self.vertices[self.faces[:, 0]], self.vertices[self.faces[:, 1]], self.vertices[self.faces[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        for i in range(3): np.add.at(norms, self.faces[:, i], face_normals)
        lengths = np.linalg.norm(norms, axis=1, keepdims=True)
        self.normals = (norms / np.where(lengths == 0, 1.0, lengths)).astype(np.float32)

    def combine(self, other, transform):
        ones = np.ones((len(other.vertices), 1), dtype=np.float32)
        hom_verts = np.hstack([other.vertices, ones])
        trans_verts = (transform @ hom_verts.T).T[:, :3]
        trans_norms = (transform[:3, :3] @ other.normals.T).T
        new_verts = np.ascontiguousarray(
            np.vstack([self.vertices, trans_verts]), dtype=np.float32,
        )
        new_norms = np.ascontiguousarray(
            np.vstack([self.normals, trans_norms]), dtype=np.float32,
        )
        new_faces = np.ascontiguousarray(
            np.vstack([self.faces, other.faces + len(self.vertices)]),
            dtype=np.uint32,
        )
        combined = Mesh(new_verts, new_faces, new_norms)
        combined.compute_normals()
        return combined

    def upload(self, dynamic=False):
        interleaved = np.ascontiguousarray(
            np.hstack([self.vertices, self.normals]), dtype=np.float32,
        )
        indices = np.ascontiguousarray(
            self.faces.flatten(), dtype=np.uint32,
        )
        self.count = indices.size
        usage = GL_DYNAMIC_DRAW if dynamic else GL_STATIC_DRAW
        # --- allocate names if first upload ---------------------------------
        if not self.vao:
            self.vao = int(glGenVertexArrays(1))
        if not self._vbo:
            self._vbo = int(glGenBuffers(1))
        if not self._ebo:
            self._ebo = int(glGenBuffers(1))
        # --- upload VBO + EBO inside the VAO --------------------------------
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo)
        glBufferData(GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, usage)
        # Vertex attribute layout (position + normal, stride 24)
        glVertexAttribPointer(0, 3, GL_FLOAT, False, 24, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, False, 24, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)
        # EBO *must* be bound last so it stays recorded in the VAO.
        # On some drivers, binding the EBO before setting attrib pointers
        # can cause the EBO association to be lost when the VBO is re-bound
        # internally by glVertexAttribPointer.
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, usage)
        glBindVertexArray(0)

    def release(self):
        if self.vao: glDeleteVertexArrays(1, [self.vao])
        if self._vbo: glDeleteBuffers(1, [self._vbo])
        if self._ebo: glDeleteBuffers(1, [self._ebo])
        self.vao = 0