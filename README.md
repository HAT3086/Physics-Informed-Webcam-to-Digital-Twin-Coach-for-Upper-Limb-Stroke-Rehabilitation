# Physics-Informed Webcam-to-Digital-Twin Coach for Upper-Limb Stroke Rehabilitation

Real-time upper-limb stroke rehabilitation assessment coupling **3D pose estimation**, **One-Euro kinematic filtering**, **MuJoCo inverse-dynamics digital twinning**, and **temporal deep learning (TCN / Transformer)** to detect compensatory movements (*trunk lean, trunk rotation, and shoulder elevation*) from a standard webcam.

---

## System Architecture

1. **Perception & Signal Conditioning (`src/rehab_coach/vision/`)**
   - Extracts metric 3D upper-body landmarks via MediaPipe Pose Landmarker (`pose_world_landmarks`), transformed into a canonical right-handed Z-up frame centered at the pelvis midpoint.
   - Smooths 3D keypoints with a vectorized **One-Euro Filter** (`min_cutoff`, `beta`, `d_cutoff`) and runs a 2-second neutral seated calibration to normalize posture baselines and limb segment lengths.
   - Computes live upper-limb kinematics: trunk forward/lateral lean, axial trunk rotation, shoulder hiking along the spine axis, shoulder elevation angles, and elbow flexion.
2. **MuJoCo Biomechanical Twin & Inverse Dynamics (`src/rehab_coach/twin/`)**
   - Retargets calibrated 3D trajectories onto a 13-DOF seated anatomical upper-body MuJoCo model via Damped Least-Squares Differential IK and computes generalized joint loads (`mj_inverse`) with green-to-red overload heatmapping.
3. **Clinical Data & Temporal AI Research Core (`src/rehab_coach/data/`, Week 4)**
   - Ingests the **Toronto Rehab Stroke Pose Dataset (TRSPD)** (19 subjects, 149 trials, 70,845 frames), generates subject-disjoint GroupKFold and LOSO split manifests, and caches offline MuJoCo IK + `mj_inverse` physics features (`world_xyz`, `qpos`, `qvel`, `qacc`, `qfrc_inverse`, `region_overloads`).
   - Benchmarks PyTorch TCN and Transformer models (Week 4) to evaluate whether physics-informed inverse-dynamics torque features improve compensation detection over raw 3D keypoints alone.
4. **Closed-Loop Coaching & Profiling (`Weeks 5–8`)**
   - Live side-by-side webcam HUD + MuJoCo joint-load visualization, latency profiling, and multi-subject robustness evaluation.

---

## Setup (`uv` + Python 3.12)

Install [`uv`](https://docs.astral.sh/uv/) if not already installed, then sync the isolated Python 3.12 environment (with PyTorch CUDA support):

```powershell
uv sync
```

Verify CUDA, MuJoCo, MediaPipe, and OpenCV:

```powershell
uv run python -c "import torch, mujoco, mediapipe, cv2; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__, mediapipe.__version__, cv2.__version__)"
```

---

## Usage (Week 1: Live 3D Pose & Compensation Telemetry)

Run the live webcam pipeline (auto-downloads `models/pose_landmarker_full.task` on first run):

```powershell
uv run python scripts/run_webcam_pose.py
```

Useful options:
- `--video path/to/clip.mp4`: Run offline on a recorded video instead of webcam.
- `--record outputs/session.npz`: Save timestamped canonical `world_xyz`, visibility, metrics, and calibration baseline for Week-2 MuJoCo IK replay.
- `--no-display --max-frames 30`: Headless benchmark / smoke run.

Hotkeys in the live window:
- `C` — Recalibrate 2-second neutral seated posture
- `R` — Toggle recording (when `--record` or default output path is enabled)
- `Q` / `Esc` — Quit

---

## Usage (Week 2: MuJoCo Biomechanical Digital Twin)

Run the MuJoCo digital twin with joint-load overload heatmaps in three modes:

```powershell
# 1. Synthetic compensation sequence (neutral -> forward lean -> lateral lean -> shoulder hike -> abduction)
uv run python scripts/run_twin_demo.py --mode synthetic

# 2. Replay a saved Week-1 .npz recording
uv run python scripts/run_twin_demo.py --mode replay --input outputs/sample_reach.npz

# 3. Live webcam + MuJoCo digital twin side-by-side
uv run python scripts/run_twin_demo.py --mode webcam
```

---

## Usage (Week 3: TRSPD Dataset & Offline Physics Features)

Download and extract TRSPD into `data/raw/trspd/`, then run parallel MuJoCo Differential IK + `mj_inverse` feature extraction into `data/processed/trspd/`:

```powershell
uv run python scripts/download_trspd.py
uv run python scripts/extract_trspd_features.py
```

---

## Running Tests

```powershell
uv run pytest -v
```

---

## Roadmap

Track current progress, weekly deliverables, and experiment ablations in [ROADMAP.md](ROADMAP.md).

