# Air3D — Code Documentation

> Detailed reference for every source file in the project.
> Files are grouped by package and ordered from lowest to highest level.

---

## Entry Point

### `run.py`
The top-level orchestrator. Contains one class — **`SystemManager`** — that owns the entire per-frame pipeline:

1. Read webcam frame → `WebcamStream.read()`
2. Submit frame to hand-tracking thread → `TrackingThread.submit_frame()`
3. Classify gestures for each detected hand → `GestureClassifier.classify()`
4. Run state machine one tick → `_state_machine()`
5. Draw 2D overlay elements (skeleton, HUD, banners) onto the CPU frame → `_overlay()`
6. Render 3D scene via OpenGL → `_render()`
7. Handle keyboard input → `_keys()`

Key responsibilities: scene lifecycle, focus/object mode switching, pinch/two-pinch/fist gesture dispatch, merge gallery phase management, OBJ import/export triggers, undo-redo, object clamping to scene bounds, and banner overlay compositing above 3D geometry via a dedicated BGRA canvas.

---

## `src/camera/`

### `webcam.py` — `WebcamStream`
Non-blocking webcam capture. A background daemon thread runs `cap.read()` in a tight loop, storing the latest frame. The main thread calls `read()` to get a copy instantly without ever blocking on I/O. Supports context-manager usage (`with WebcamStream() as s`). Configuration (device index, resolution) is read from `AppSettings`.

---

## `src/geometry/`

### `mesh.py` — `Mesh`
Core GPU data class. Stores `vertices` (Nx3 float32 array), `faces` (Mx3 uint32 array), and `normals`. Key methods:
- `compute_normals()` — area-weighted vertex normal averaging
- `upload()` — creates a VAO + VBO + EBO on the GPU
- `release()` — deletes those GPU objects
- `combine(other, transform)` — concatenates two meshes (used by merge)

### `primitives.py`
Factory functions that construct standard shapes and return ready-to-use `Mesh` objects. All use CCW winding. Functions: `create_cube`, `create_sphere` (UV-sphere), `create_cylinder`, `create_pyramid`, `create_plane`.

### `topology.py`
Mesh-level Boolean and topology helpers — edge detection, adjacency queries, and helper utilities used by the merge/split workflow.

---

## `src/gestures/`

### `static.py`
Pure, single-frame predicate functions. Each function takes a list of `Landmark` objects and returns `True`/`False`. These are the atomic building blocks used by the classifier. Examples: `is_pinch()`, `is_fist()`, `is_open_palm()`, `is_thumb_up()`, `is_hangloose()`.

### `classifier.py` — `GestureClassifier`, `Gesture`
Stateful gesture recogniser with temporal anti-flicker. Maintains a rolling deque of the last N raw labels per hand. A gesture is reported only when it achieves a minimum consensus across the window, eliminating one-frame spikes. Exports the `Gesture` enum: `NONE`, `PINCH`, `FIST`, `OPEN_PALM`, `THUMB_UP`, `THUMB_DOWN`, `HANGLOOSE`, `POINTING`.

---

## `src/hand_tracking/`

### `detector.py` — `HandDetector`, `TrackingThread`
**`HandDetector`** wraps MediaPipe Hands. For each detected hand it produces 21 `Landmark` structs, each carrying pixel coordinates `(px, py)`, normalised MediaPipe coordinates `(nx, ny, nz)`, and OpenGL NDC coordinates `(gl_x, gl_y, gl_z)`. Also exposes `get_distance()` and `get_distance_gl()` for landmark-to-landmark measurements.

**`TrackingThread`** runs `HandDetector.find_hands()` in a background thread. The main loop submits frames via `submit_frame()` and reads results via `get_latest_landmarks()` — both non-blocking. This decouples MediaPipe inference (typically 15–30 FPS) from the OpenGL render loop (60+ FPS).

---

## `src/interaction/`

### `manager.py` — `Scene`, `SceneObject`, `MergeComponent`
**`SceneObject`** represents one 3D object: `mesh`, `position`, `rotation` (4×4 matrix), `scale`, `color`, `merge_components` (list of split-back records), and an optional `_focus_matrix` override for focus mode.

**`Scene`** manages the list of objects with `add_object()`, `remove_object()`, `get()`, `find_nearest_object()`, merge/unmerge helpers, and an undo/redo stack backed by `copy.deepcopy`. After each `undo()` or `redo()`, `_reupload_meshes()` re-uploads all mesh GPU data to replace the stale VAO/VBO handles that deepcopy preserves but renders invalid.

### `state_machine.py` — `InteractionState`
Finite-state machine with states: `IDLE`, `HOVER`, `PINCH`, `GRAB`, `SCALE`, `ROTATE`, `FOCUS`. Transition logic is pure — it reads the current gesture + cursor position and returns the next state. `run.py` owns all side-effects; the state machine only decides what the next state should be.

### `selector.py` — `ObjectSelector`
Spatial hit-testing. Given a 3D cursor position and a list of scene objects, `find_nearest()` returns the ID of the closest object within a configurable radius. Used every frame in HOVER state to drive the selection highlight.

### `transform_controller.py`
Math-only module. Contains `build_model_matrix(position, scale, rotation)` which composes a 4×4 TRS model matrix. Also contains `apply_rotation_delta()` for accumulating wrist-rotation increments into an object's rotation matrix.

### `snap_engine.py` — `SnapEngine`, `classify_shape`
Shape-aware merge snapping. `classify_shape()` identifies whether a mesh is a sphere, cylinder, or flat-faced solid. `compute_flush_offset()` returns the world-space translation needed to place one object exactly flush against a face of another, accounting for each shape's bounding geometry so merged objects never clip or float.

### `tools.py` — `ToolManager`
Manages the active application mode (`OBJECT`, `EDIT`, `BUILD`) and active tool within each mode (`SELECT`, `MERGE`, `SPLIT`, `CLONE`). Exposes the current mode/tool as properties read by the HUD.

### `modifiers.py`
Ghost (preview) mesh logic for BUILD mode. Generates translucent outline versions of all primitive shapes so the user can visualise where a new shape will be spawned before confirming placement.

### `rotation_damper.py` — `RotationDamper`
Quaternion-space rotation smoothing. Converts accumulated axis-angle deltas to quaternions, SLERP-interpolates toward the target, and converts back to a rotation matrix. Prevents jittery rotations from raw wrist-angle measurements.

---

## `src/renderer/`

### `engine.py` — `Renderer`
OpenGL 3.3 core-profile renderer. Responsibilities:
- Manages the GLFW window lifecycle.
- `draw_background(frame)` — uploads the webcam BGR frame as a fullscreen quad texture (the AR background).
- `render_mesh(obj, view, proj, color, mode)` — binds the object's VAO and issues a draw call using a Phong + ambient GLSL shader.
- `draw_overlay(bgra_frame)` — composites a BGRA numpy array above all 3D geometry using alpha blending with depth-test disabled. Used to render the notification banners.
- `end_frame()` — swaps front/back buffers.
- `cycle_render_mode()` — toggles wireframe / solid / point-cloud rendering.

### `camera_3d.py` — `Camera3D`
Computes view and projection matrices. `get_view_matrix()` returns a look-at matrix positioned slightly behind the AR plane. `get_projection_matrix()` returns a perspective matrix matched to the webcam's aspect ratio. Both are updated if the window is resized.

### `effects.py`
OpenCV-based holographic hand skeleton drawing. `draw_holographic_hand()` draws luminous bone connections and joint circles for each detected hand landmark, styled with colour-coded glow lines distinguishing finger groups.

---

## `src/ui/`

### `overlays.py` — `SpatialOverlay`, `ExportNotification`, `ImportNotification`
**`SpatialOverlay`**: A billboard AR label drawn next to the selected object, showing live Scale, Rotation (Euler angles), and Position values. Uses `world_to_screen()` to project the 3D anchor into 2D pixel coordinates.

**`ExportNotification`**: Timed "⬇ SCENE EXPORTED" banner shown after a Blender export. Electric cyan/yellow colour palette. 2.5-second fadeout.

**`ImportNotification`**: Timed "⬆ IMPORTED (N files)" banner shown after an OBJ import. Teal/mint-green palette — visually distinct from the export banner.

### `overlay_advanced.py` — `AdvancedHUD`
Full-screen heads-up display rendered with OpenCV. Draws the active mode/tool indicator, per-hand gesture label badges, frame stats (FPS, object count, vertex count), the gesture guide panel, object performance bar, and hand skeleton bounding boxes.

---

## `src/utils/`

### `config.py` — `AppSettings`, `settings`
Pydantic-settings based configuration. Reads a `.env` file from the project root. Exposes `settings` as a module-level singleton imported throughout the codebase. Variables: `camera_index`, `frame_width`, `frame_height`, `hand_confidence`.

### `exporter.py` — `Exporter`
Static export utility. Methods:
- `export_to_obj(scene, path)` — Wavefront OBJ with one `g` group per scene object; model matrices baked into vertex positions.
- `export_to_stl(scene, path)` — Binary STL with face normals computed on the fly.
- `export_to_blend(scene, path)` — Writes OBJ, generates a Blender Python import script, and optionally runs Blender headlessly in a daemon thread to produce a `.blend` file.

### `importer.py` — `Importer`
Pure-Python OBJ parser (no external dependencies beyond NumPy). `scan_folder(folder)` returns sorted `.obj` paths. `load_obj(path)` parses `v`, `vn`, `f` directives, fan-triangulates quads/n-gons, centres the mesh at the origin, scales it to a 1.0-unit bounding sphere, and returns an uploaded GPU `Mesh`.

### `math3d.py`
Linear-algebra utility functions used by the interaction and renderer layers. Includes matrix decomposition helpers, normalisation, and quaternion ↔ rotation-matrix conversions.

### `profiler.py` — `PerformanceMonitor`
Per-frame timing profiler. Tracks frame time, `_overlay()` duration, `_render()` duration, and MediaPipe latency. Renders a sparkline graph on the webcam frame when the profiler overlay is active (`P` key).

---

## Data-Flow Diagram

```
WebcamStream ──▶ TrackingThread ──▶ GestureClassifier
      │                │                    │
      │         DetectedHand(s)        Gesture enum
      │                │                    │
      └────────────────┴────────────────────┘
                       │
               SystemManager._state_machine()
                       │
           ┌───────────┴───────────┐
           │                       │
     Scene.objects            InteractionState
     (SceneObject[])          (IDLE/HOVER/GRAB/…)
           │                       │
           └───────────┬───────────┘
                       │
           ┌───────────▼───────────┐
           │      _overlay()       │  ← CPU: cv2 drawing on webcam frame
           │    + banner section   │     (restored for gallery, swapped for banners)
           └───────────┬───────────┘
                       │
           ┌───────────▼───────────┐
           │      _render()        │  ← GPU: OpenGL draw calls
           │  draw_background()    │
           │  render_mesh() ×N     │
           │  draw_overlay(BGRA)   │  ← notification banners composited on top
           │  end_frame()          │
           └───────────────────────┘
```

---