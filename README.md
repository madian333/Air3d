#  Air3D  Hand-Tracking 3D Workspace

> **Sculpt, merge, and export 3D geometry with nothing but your bare hands.**

Air3D turns your webcam into a touchless 3D modelling interface. MediaPipe tracks your hand landmarks in real-time; OpenGL renders a live augmented-reality scene on top of your camera feed. Every action — moving objects, scaling them, fusing them together, exporting the scene (dual thumb‑up) — is triggered by a natural hand gesture.

The gesture classifier is a PyTorch MLP trained on hand-landmark data collected with the bundled `training/` toolkit. At runtime the model is served as an ONNX graph so PyTorch is not required to run the app.

---

##  Requirements

| Dependency | Version | Used for |
|---|---|---|
| Python | **3.11.9** (recommended) | Runtime |
| OpenCV |  4.9 | Camera capture & display |
| MediaPipe |  0.10 | Hand landmark detection |
| NumPy |  1.26 | Numerics |
| PyOpenGL + accelerate |  3.1.7 | 3D rendering |
| GLFW |  2.7 | Window / OpenGL context |
| ONNX Runtime |  1.17 | Inference (no PyTorch at runtime) |
| pydantic / pydantic-settings |  2.0 | Configuration |
| python-dotenv |  1.0 | `.env` loading |
| PyTorch |  2.0 | Training only (`training/`) |
| scikit-learn |  1.3 | Training only (`training/`) |
| joblib |  1.3 | Scaler / encoder persistence |

A **webcam** is required. An **NVIDIA/AMD GPU** with OpenGL 3.3+ support is strongly recommended for smooth rendering.

---

##  Getting Started

### 1. Install Python 3.11.9

Air3D is tested against **Python 3.11.9**. Using a different version (especially 3.12+) may cause compatibility issues with MediaPipe and PyOpenGL.

- **Windows / macOS / Linux**  download the installer from the official site:  
   https://www.python.org/downloads/release/python-3119/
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

---

### 6. Configure (optional)

Create a `.env` file in the project root to override default settings:

```bash
# Windows (PowerShell)
copy NUL .env

# macOS / Linux
touch .env
```

Then open `.env` and add any of the following:

```ini
CAMERA_INDEX=0
FRAME_WIDTH=1280
FRAME_HEIGHT=720
HAND_CONFIDENCE=0.7
```

| Variable | Default | Description |
|---|---|---|
| `CAMERA_INDEX` | `0` | OpenCV webcam index (0 = first camera, 2 = third, etc.). **If you have multiple capture devices choose the appropriate index; some systems list a built-in camera as 1 instead of 0.** |
| `FRAME_WIDTH` | `1280` | Capture resolution width |
| `FRAME_HEIGHT` | `720` | Capture resolution height |
| `HAND_CONFIDENCE` | `0.7` | MediaPipe detection/tracking threshold (0.01.0) |

---

### 7. Run the application

```bash
python run.py
```

A window opens showing your webcam feed with 3D objects overlaid on it. Hold your hands in front of the camera to start interacting.

> **Tip:** If you close the terminal and come back later, remember to activate the virtual environment again (step 4) before running the app.

---

## Gesture Dictionary

Air3D recognises seven distinct hand shapes. Each one maps to a specific action.

| Gesture      | Shape                                          | Description                                                         |
|--------------|------------------------------------------------|---------------------------------------------------------------------|
| **PINCH**    | Index-finger tip touches thumb tip            | Selects and moves objects                                           |
| **FIST**     | All four fingers curl into the palm           | Locks an object for multi-gesture operations                        |
| **OPEN PALM**| All five fingers extended outward             | Releases / deselects the current object                             |
| **THUMB UP** | Thumb extended, all others closed             | Clones the selected object                                          |
| **THUMB DOWN**| Thumb pointing down, others closed           | Confirms a merge selection                                          |
| **HANGLOOSE**| Thumb + pinky extended, middle fingers closed | Used for render‑mode toggle when shown on both hands                |
| **POINTING** | Only index finger extended                    | Navigates merge-gallery slots                                       |

---

##  App Modes

Air3D has two main modes, switchable with **`Tab`**:

### Object Mode (default)
Full scene is visible. You can select, move, scale, merge, and manipulate any object.

### Edit / Focus Mode
A selected object fills the view for close-up editing. Press **`Tab`** again or release the object to return.

---

## Interaction Guide — Step by Step

### Selecting an Object
1. Move your **right hand's index finger** near an object until it highlights.
2. **Pinch** (bring index tip to thumb tip) to grab it.
3. The selection panel (scale, rotation, position) appears next to the object.

### Moving an Object
- While **Pinching**, move your hand  the object follows your wrist position.

### Scaling an Object
- **Pinch with both hands simultaneously** on the object.
- Move your hands **apart** to scale up, **together** to scale down.

### Rotating an Object
- **Fist with one hand** while **Pinching with the other** on the same object.
- Rotate your pinching hand to spin the object.

### Cloning an Object
- While an object is **Pinched** (selected), raise your **Thumb Up** with the same hand.
- A clone appears at an offset position.

### Fling to Delete
- While holding an object, **flick your wrist** quickly.
- The object is removed from the scene.

### Merging Two Objects
1. Switch to **Edit Mode** (press **`Tab`**).
2. **Fist** your left hand on the primary object to lock it.
3. **Pinch** your right hand on the secondary object.
4. The merge gallery appears — choose a face slot by hovering to snap the secondary onto the primary.
5. Give a **Thumb Up** to confirm, or hover CANCEL to abort.

### Splitting a Merged Object
1. **Pinch** the merged object to select it.
2. Make a **Fist** with the same hand  the last-merged component splits back off.

### Importing OBJ Files
1. Place any `.obj` file inside the `imports/` folder at the project root.
2. The file is auto-loaded on startup.
3. Press **`I`** at any time during a session to scan for newly added files.
4. A teal **" IMPORTED"** banner confirms the import.

### Exporting to Blender
- Perform a **thumb-up** gesture with **both hands simultaneously**.  
- The entire scene is exported to the `exports/` folder as `.obj` plus a Blender import script.
- A 5-second cooldown prevents accidental double-saves.
- If Blender is installed and on your system `PATH`, a `.blend` file is created automatically.

---

##  Keyboard Shortcuts

| Key | Action |
|---|---|
| `Tab` | Toggle Object Mode  Edit/Focus Mode |
| `I` | Refresh `imports/` folder (load new OBJ files) |
| `S` | Export scene as OBJ + STL |
| `R` | Cycle render mode (solid / wireframe / ) |
| `P` | Toggle performance profiler overlay |
| `G` | Toggle gesture guide overlay |
| `D` | Duplicate selected object |
| `Ctrl+Z` | Undo |
| `Ctrl+Y` | Redo |
| `Esc` / close window | Quit |

---

##  Project Structure

```
air3d/
 run.py                          # Entry point  main application loop
 requirements.txt
 _export_onnx.py                 # One-shot: export trained .pt to .onnx
 _clean_comments.py              # Utility: strip # comments from source
 .env.example
 imports/                        # Drop .obj files here for auto-import
 exports/                        # Scene exports land here
 training/                       # Gesture data collection & model training
    gesture_data_collector.py   # Interactive data recorder (standalone)
    feature_extractor.py        # Landmark  63-dim feature vector
    dataset_writer.py           # CSV / JSON I/O helpers
    config.py                   # Training constants
    gesture_model_training.ipynb
    data/
       raw_samples.csv         # Collected landmark samples
       session_info.json       # Session metadata
    models/
        gesture_mlp_best.pt     # Trained PyTorch weights
        gesture_mlp_best.onnx   # ONNX export  loaded by the app
        scaler.pkl              # StandardScaler fitted on training data
        label_encoder.pkl       # LabelEncoder for class names
 src/
     camera/
        webcam.py               # Threaded webcam capture
     geometry/
        mesh.py                 # GPU-ready Mesh data class
        primitives.py           # Cube, sphere, cylinder, pyramid, plane
        topology.py             # Mesh boolean / combine helpers
     gestures/
        classifier.py           # Gesture recognition with anti-flicker buffer
        static.py               # Raw single-frame gesture predicates
     hand_tracking/
        detector.py             # MediaPipe wrapper + threaded tracking
     interaction/
        manager.py              # Scene + SceneObject + undo/redo
        state_machine.py        # HOVER / PINCH / GRAB / FOCUS states
        selector.py             # Nearest-object hit-testing
        transform_controller.py # Position / scale / rotation math
        snap_engine.py          # Shape-aware zero-gap merge snapping
        tools.py                # Tool/mode management
        modifiers.py            # Build mode ghost mesh logic
        rotation_damper.py      # Quaternion-smooth rotation damping
     renderer/
        engine.py               # OpenGL 3.3 core renderer
        camera_3d.py            # View + projection matrices
        effects.py              # Holographic hand skeleton drawing
     ui/
        overlays.py             # Billboard labels, export/import banners
        overlay_advanced.py     # HUD, gesture guide, tool panel
     utils/
         config.py               # .env settings via pydantic-settings
         exporter.py             # OBJ / STL / Blender export
         importer.py             # OBJ import + mesh normalisation
         math3d.py               # Linear-algebra helpers
         profiler.py             # Per-frame performance monitor
```

---

##  Gesture Training

The `training/` folder is a self-contained toolkit for recording new gesture samples and retraining the classifier. You only need this if you want to add new gestures, retrain on your own data, or improve accuracy.

### Collecting Data

Run the interactive recorder from the project root:

```bash
python training/gesture_data_collector.py
```

You will be prompted for a **User ID** (e.g. `omar`, `friend1`). The webcam opens and you can begin recording samples.

#### Recorder Controls

| Key | Action |
|-----|--------|
| `1``0` | Select gesture (PINCH, OPEN_PALM, FIST, THUMB_UP, THUMB_DOWN, HANGLOOSE, POINTING, TWO, THREE, FOUR) |
| `H` | Toggle hand filter (ANY / LEFT / RIGHT) |
| `R` | Start recording (3-s countdown  5-s capture) |
| `Q` | Quit |

#### How Recording Works

1. Select a gesture with a number key.
2. Optionally press **H** to filter by hand (LEFT / RIGHT / ANY).
3. Press **R**  a 3-second countdown gives you time to position your hand.
4. The system records for 5 seconds at 20 samples/s.
5. Only frames with a confidently detected hand (21 landmarks, score  0.7) are kept.
6. Repeat with slight angle / distance variations.

**Target:** ~150250 clean samples per gesture per user.

#### Feature Vector (v1)

Each sample is a **63-dimensional** vector:

1. Extract 21 MediaPipe hand landmarks (x, y, z).
2. Subtract wrist position (translation normalisation).
3. Divide by the wrist  middle-finger-MCP distance (scale normalisation).
4. Flatten to `[lm0_x, lm0_y, lm0_z, lm1_x, , lm20_z]`.

### Training the Model

Open and run `training/gesture_model_training.ipynb`. The notebook covers:

1. Load & inspect the dataset
2. Explore class distribution
3. Preprocess features (StandardScaler, LabelEncoder)
4. Train a 3-layer MLP with early stopping
5. Evaluate with a confusion matrix
6. Honest evaluation with a **burst-aware split** (removes temporal data leakage from consecutive recording frames)
7. Save the final model to `training/models/`

**Model architecture:**

```
Input (63)  Dense(256)  BatchNorm  ReLU  Dropout(0.3)
            Dense(128)  BatchNorm  ReLU  Dropout(0.3)
            Dense(64)   BatchNorm  ReLU  Dropout(0.2)
            Dense(10)   Softmax
```

After training, export the model to ONNX so the app can use it without PyTorch:

```bash
python _export_onnx.py
```

This writes `training/models/gesture_mlp_best.onnx`, which the app loads via ONNX Runtime.

---

##  Tips & Tricks

- **Lighting matters**  good ambient lighting behind you dramatically improves hand detection.
- **Background contrast**  a plain, non-skin-coloured background helps MediaPipe distinguish hands.
- **HAND_CONFIDENCE**  lower it (e.g. `0.5`) in poor lighting; raise it (e.g. `0.9`) to reduce false detections.
- **Blender exports**  even without Blender on PATH, the `.obj` + Python import script in `exports/` can be run manually: `blender --background --python exports/<file>_open_in_blender.py`.- **Render toggle** — you can cycle render mode (solid/wireframe/etc.) by showing the hangloose gesture on both hands; the `R` key also performs the same action.- **Multiple cameras**  if your built-in webcam conflicts with Air3D, try `CAMERA_INDEX=1` or `2` in `.env`.
- **Retraining**  after collecting new data, re-run the notebook and then `python _export_onnx.py` to update the model used by the app.

---

##  License

MIT  see `LICENSE` for details.