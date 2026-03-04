# ✋ Air3D — Hand-Tracking 3D Workspace

> **Sculpt, merge, and export 3D geometry with nothing but your bare hands.**

Air3D turns your webcam into a touchless 3D modelling interface. MediaPipe tracks your hand landmarks in real-time; OpenGL renders a live augmented-reality scene on top of your camera feed. Every action — moving objects, scaling them, fusing them together, saving to Blender — is triggered by a natural hand gesture.

---

## 📋 Requirements

| Dependency | Version |
|---|---|
| Python | **3.11.9** (recommended) |
| OpenCV | ≥ 4.9 |
| MediaPipe | ≥ 0.10 |
| NumPy | ≥ 1.26 |
| PyOpenGL + accelerate | ≥ 3.1.7 |
| GLFW | ≥ 2.7 |
| pydantic / pydantic-settings | ≥ 2.0 |
| python-dotenv | ≥ 1.0 |

A **webcam** is required. An **NVIDIA/AMD GPU** with OpenGL 3.3+ support is strongly recommended for smooth rendering.

---

##  Getting Started

### 1. Install Python 3.11.9

Air3D is tested against **Python 3.11.9**. Using a different version (especially 3.12+) may cause compatibility issues with MediaPipe and PyOpenGL.

- **Windows / macOS / Linux** — download the installer from the official site:  
  👉 https://www.python.org/downloads/release/python-3119/
- During installation on Windows, tick **"Add Python to PATH"** before clicking Install.
- Verify the installation:

```bash
python --version
# Expected: Python 3.11.9
```

---

### 2. Clone the repository

```bash
git clone https://github.com/your-org/air3d.git
cd air3d
```

---

### 3. Create a virtual environment

A virtual environment isolates Air3D's dependencies from the rest of your system.

```bash
# Windows
python -m venv venv

# macOS / Linux
python3.11 -m venv venv
```

---

### 4. Activate the virtual environment

You must activate the environment **every time** you open a new terminal before running the app.

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Windows (Command Prompt)
venv\Scripts\activate.bat

# macOS / Linux
source venv/bin/activate
```

Your terminal prompt will change to show `(venv)` when the environment is active.

---

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

This installs OpenCV, MediaPipe, PyOpenGL, GLFW, pydantic, and all other required packages into the virtual environment.

---

### 6. Configure (optional)

Create a `.env` file in the project root to override default settings:

```bash
# Windows (PowerShell)
copy NUL .env

# macOS / Linux
touch .env
```

Then open `.env` in any text editor and add any of the following variables:

```ini
CAMERA_INDEX=0
FRAME_WIDTH=1280
FRAME_HEIGHT=720
HAND_CONFIDENCE=0.7
```

| Variable | Default | Description |
|---|---|---|
| `CAMERA_INDEX` | `0` | OpenCV webcam index (0 = first camera, 2 = third, etc.) |
| `FRAME_WIDTH` | `1280` | Capture resolution width |
| `FRAME_HEIGHT` | `720` | Capture resolution height |
| `HAND_CONFIDENCE` | `0.7` | MediaPipe detection/tracking threshold (0.0–1.0) |

---

### 7. Run the application

Make sure the virtual environment is **active** (see step 4), then:

```bash
python run.py
```

A window opens showing your webcam feed with 3D objects overlaid on it. Hold your hands in front of the camera to start interacting.

> **Tip:** If you close the terminal and come back later, remember to activate the virtual environment again (step 4) before running the app.

---

## 🖐️ Gesture Dictionary

Air3D recognises seven distinct hand shapes. Each one maps to a specific action.

### Core Gestures

| Gesture | Shape | Description |
|---|---|---|
| **PINCH** ✌️→👌 | Index-finger tip touches thumb tip | The primary "grab" gesture — selects and moves objects |
| **FIST** ✊ | All four fingers curl into the palm | Locks an object for multi-gesture operations |
| **OPEN PALM** 🖐️ | All five fingers extended outward | Releases / deselects the current object |
| **THUMB UP** 👍 | Thumb extended, all others closed | Clones the selected object |
| **THUMB DOWN** 👎 | Thumb pointing down, others closed | Confirms a merge selection |
| **HANGLOOSE** 🤙 | Thumb + pinky extended, middle fingers closed | Exports the full scene to Blender format |
| **POINTING** 👉 | Only index finger extended | Navigates merge-gallery slots |

---

## 🎮 App Modes

Air3D has two main modes, switchable with **`Tab`**:

### Object Mode (default)
Full scene is visible. You can select, move, scale, merge, and manipulate any object.

### Edit / Focus Mode
A selected object fills the view for close-up editing. Press **`Tab`** again or release the object to return.

---

## ✋ Interaction Guide — Step by Step

### Selecting an Object
1. Move your **right hand's index finger** near an object until it highlights.
2. **Pinch** (bring index tip to thumb tip) to grab it.
3. The selection panel (scale, rotation, position) appears next to the object.

### Moving an Object
- While **Pinching**, move your hand around the 3D space — the object follows your wrist position.

### Scaling an Object
- **Pinch with both hands simultaneously** on the object.
- Move your hands **apart** to scale up, **together** to scale down.

### Rotating an Object
- **Fist with one hand** while **Pinching with the other** on the same object.
- Rotate your pinching hand to spin the object.

### Cloning an Object
- While an object is **Pinched** (selected), raise your **Thumb Up** 👍 with the same hand.
- A clone appears at an offset position.

### Fling to Delete
- While holding an object, **flick your wrist** quickly (high velocity throw).
- The object is removed from the scene.

### Merging Two Objects
1. Switch to **Edit Mode** (press **`Tab`**).
2. **Fist** your left hand on the primary object to lock it.
3. **Pinch** your right hand on the secondary object.
4. The merge gallery appears — choose a face slot by hovering to snap the secondary onto the primary.
5. Give a **Thumb Up** 👍 to confirm, or hover CANCEL to abort.

### Splitting a Merged Object
1. **Pinch** the merged object to select it.
2. Make a **Fist** with the same hand — the last-merged component splits back off.

### Importing OBJ Files
1. Place any `.obj` file inside the `imports/` folder at the project root.
2. The file is auto-loaded on startup.
3. Press **`I`** at any time during a session to scan for newly added files.
4. A teal **"⬆ IMPORTED"** banner confirms the import.

### Exporting to Blender
- Make the **Hangloose** 🤙 gesture with your **right hand**.
- The entire scene is exported to the `exports/` folder as `.obj` + a Blender import script.
- A 5-second cooldown prevents accidental double-saves.
- If Blender is installed and on your system `PATH`, a `.blend` file is created automatically.

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Tab` | Toggle Object Mode ↔ Edit/Focus Mode |
| `I` | Refresh `imports/` folder (load new OBJ files) |
| `S` | Export scene as OBJ + STL |
| `R` | Cycle render mode (solid / wireframe / …) |
| `P` | Toggle performance profiler overlay |
| `G` | Toggle gesture guide overlay |
| `D` | Duplicate selected object |
| `Ctrl+Z` | Undo |
| `Ctrl+Y` | Redo |
| `Esc` / close window | Quit |

---

## 📁 Project Structure

```
air3d/
├── run.py                    # Entry point — SystemManager main loop
├── requirements.txt
├── .env.example
├── imports/                  # Drop .obj files here for auto-import
├── exports/                  # Scene exports land here
└── src/
    ├── camera/
    │   └── webcam.py         # Threaded webcam capture
    ├── geometry/
    │   ├── mesh.py           # GPU-ready Mesh data class
    │   ├── primitives.py     # Cube, sphere, cylinder, pyramid, plane factories
    │   └── topology.py       # Mesh boolean / combine helpers
    ├── gestures/
    │   ├── classifier.py     # Gesture recognition with anti-flicker buffering
    │   └── static.py         # Raw single-frame gesture predicates
    ├── hand_tracking/
    │   └── detector.py       # MediaPipe wrapper + threaded tracking
    ├── interaction/
    │   ├── manager.py        # Scene + SceneObject + undo/redo
    │   ├── state_machine.py  # HOVER / PINCH / GRAB / FOCUS state machine
    │   ├── selector.py       # Nearest-object hit-testing
    │   ├── transform_controller.py # Position / scale / rotation math
    │   ├── snap_engine.py    # Shape-aware zero-gap merge snapping
    │   ├── tools.py          # Tool/mode management
    │   ├── modifiers.py      # Build mode ghost mesh logic
    │   └── rotation_damper.py # Quaternion-smooth rotation damping
    ├── renderer/
    │   ├── engine.py         # OpenGL 3.3 core renderer
    │   ├── camera_3d.py      # View + projection matrices
    │   └── effects.py        # Holographic hand skeleton drawing
    ├── ui/
    │   ├── overlays.py       # Billboard labels, export/import banners
    │   └── overlay_advanced.py # HUD, gesture guide, tool panel
    └── utils/
        ├── config.py         # .env settings via pydantic-settings
        ├── exporter.py       # OBJ / STL / Blender export
        ├── importer.py       # OBJ import + mesh normalisation
        ├── math3d.py         # Linear-algebra helpers
        └── profiler.py       # Per-frame performance monitor
```

---

## 🤝 Tips & Tricks

- **Lighting matters** — good ambient lighting behind you dramatically improves hand detection.
- **Background contrast** — a plain, non-skin-coloured background helps MediaPipe distinguish hands.
- **HAND_CONFIDENCE** — lower it (e.g. `0.5`) in poor lighting; raise it (e.g. `0.9`) to reduce false detections.
- **Blender exports** — even without Blender on PATH, the `.obj` + Python import script in `exports/` can be run manually: `blender --background --python exports/<file>_open_in_blender.py`.
- **Multiple cameras** — if your built-in webcam conflicts with Air3D, try `CAMERA_INDEX=1` or `2` in `.env`.

---

## 📄 License

MIT — see `LICENSE` for details.
