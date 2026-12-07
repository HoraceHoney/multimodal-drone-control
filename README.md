# Multimodal Drone Control (CV Detection + Voice + Sign Commands)

Hardware-agnostic drone autonomy & operator control stack combining:
- **CV Object Detection & Visual Servoing** (YOLOv8 or built-in OpenCV HOG person detection + IoU tracking + PID target following)
- **Hand Sign / Gesture Commands** (MediaPipe Hands + temporal debouncing)
- **Voice Commands** (Vosk / faster-whisper offline ASR + wake-word intent parser + terminal text injection fallback)
- **Priority Safety Supervisor** (`ESTOP` > `FAILSAFE` > `OVERRIDE` > `VOICE`/`SIGN` > `CV_TRACKER`)
- **Pluggable Flight Backends** (`SimWebcamBackend` default, plus `MavlinkBackend` and `TelloBackend`)

## Quick Start

### 1. Visual 3D Simulator (Recommended for Demo)
Shows a split-screen window with the **Drone Onboard FPV Camera** (real CV person detection), **3D Arena View** (drone, walking person, random obstacles, LiDAR avoidance rays), and optional **Webcam Hand-Sign PiP**:

```powershell
.\.venv\Scripts\python.exe demo_sim.py
```

Controls in simulator:
- `[O]` Takeoff | `[F]` Follow Person | `[L]` Land | `[H]` Hover
- `[W/A/S/D]` Manual velocity nudge
- `[N]` Generate new random obstacles | `[P]` Pause/resume walking person
- `[X]` Emergency Stop | `[R]` Reset E-Stop | `[Q]` Quit
- You can also type voice phrases in the terminal (`aero takeoff`, `aero follow me`, `aero move left`, `aero land`).

### 2. Eclipse SUMO + TraCI City Simulation
Runs a real Eclipse SUMO urban grid with a walking pedestrian, random obstacle polygons, and live TraCI-connected drone flight + CV FPV window:

```powershell
.\.venv\Scripts\python.exe sumo_drone.py
```

Headless SUMO verification:
```powershell
.\.venv\Scripts\python.exe sumo_drone.py --headless --scripted-demo --frames 220
```

### 3. Live Webcam / Hardware Mode

```powershell
.\.venv\Scripts\python.exe main.py
```

Headless smoke test (no GUI window required):

```powershell
.\.venv\Scripts\python.exe main.py --headless --frames 30
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Deep Learning Training (Local & Google Colab)
- **Colab Notebooks (`colab/`):**
  - `colab/01_train_hand_sign_mlp_colab.ipynb` — Expanded 18,000-sample Hand-Sign MLP trainer -> `models/sign_mlp.pt`
  - `colab/02_train_voice_intent_colab.ipynb` — Expanded 10,200-utterance Voice Intent MLP trainer -> `models/voice_intent_mlp.pt`
  - `colab/03_train_drone_yolov8_colab.ipynb` — Drone-POV YOLOv8n (`person` + `obstacle`) trainer on Colab T4 GPU (upload `data/drone_yolo_dataset.zip`) -> `models/drone_yolov8n.pt`
  - `colab/04_train_nav_policy_colab.ipynb` — 25,000-sample Navigation & Obstacle-Avoidance `NavPolicyMLP` trainer -> `models/nav_policy.pt`
- **Local Dataset & Training Commands:**
  - `.\.venv\Scripts\python.exe -m ml.train_sign_mlp`
  - `.\.venv\Scripts\python.exe -m ml.train_voice_intent`
  - `.\.venv\Scripts\python.exe -m ml.export_yolo_dataset --num-images 400`

## Voice Commands (default wake word: `aero`)
- `aero takeoff` / `aero land` / `aero hover` / `aero stop`
- `aero follow me` / `aero stop following`
- `aero move left` / `right` / `forward` / `back` / `up` / `down`
- `aero turn left` / `turn right`
- `emergency stop` (bypasses wake word)

## Hand Sign Commands (500 ms hold, 250 ms for E-Stop)
- **Thumbs Up**: Takeoff / Confirm
- **Open Palm**: Hover / Stop
- **Closed Fist**: Land
- **Peace / Victory**: Toggle Follow Mode
- **Index Point (Left/Right/Up/Down)**: Directional nudge
- **Two Open Palms**: Emergency Stop
