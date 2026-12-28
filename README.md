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
3. **Clinical Data & Temporal AI Research Core (`src/rehab_coach/data/`, `src/rehab_coach/models/`)**
   - Ingests the **Toronto Rehab Stroke Pose Dataset (TRSPD)** (19 subjects, 149 trials, 70,845 frames), generates subject-disjoint GroupKFold and LOSO split manifests, and caches offline MuJoCo IK + `mj_inverse` physics features (`world_xyz`, `qpos`, `qvel`, `qacc`, `qfrc_inverse`, `region_overloads`).
   - Trains and benchmarks causal PyTorch **TCN** and lightweight **Temporal Transformer** classifiers across `raw_xyz`, `ik_kinematics`, and `physics_informed` feature representations under zero-leakage cross-subject validation.
4. **Closed-Loop Real-Time Coach (`src/rehab_coach/app/`, `scripts/run_coach.py`)**
   - Connects threaded webcam capture, MediaPipe 3D pose + One-Euro + 2s calibration, MuJoCo Differential IK/`mj_inverse`, causal sliding-window PyTorch inference, anti-flicker hysteresis coaching cues, and per-stage latency profiling alongside the live MuJoCo joint-load viewer.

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

## Usage (Week 4: Temporal Models & Physics-Informed Ablation)

Run the full 2 × 3 ablation benchmark (`TCN` and `Transformer` across `raw_xyz`, `ik_kinematics`, and `physics_informed` on `group_kfold_5`) and export the best checkpoint to `models/rehab_classifier_best.pth`:

```powershell
uv run python -u scripts/run_ablation.py
```

Or train a single configuration:

```powershell
uv run python scripts/train_model.py --model tcn --features raw_xyz --split group_kfold_5
```

Verified `group_kfold_5` (25 epochs, CUDA RTX 4060) results:

| Model | Feature Set | Dim | Params | OOF Macro-F1 | OOF Macro-AUROC | Stroke Any-Comp AUROC | GPU / CPU Lat (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tcn` | `raw_xyz` | 27 | 102,404 | 0.5722 | **0.8183** | 0.6107 | 1.63 / 1.52 |
| `tcn` | `ik_kinematics` | 26 | 102,340 | 0.5721 | 0.7954 | **0.6294** | 1.60 / 1.71 |
| `tcn` | `physics_informed` | 39 | 103,172 | 0.5642 | 0.7829 | 0.5807 | 1.59 / 1.53 |
| `transformer` | `raw_xyz` | 27 | 69,508 | **0.5871** | 0.7939 | 0.6118 | **0.77 / 0.47** |
| `transformer` | `ik_kinematics` | 26 | 69,444 | 0.5545 | 0.7651 | 0.6043 | 0.79 / 0.51 |
| `transformer` | `physics_informed` | 39 | 70,276 | 0.5462 | 0.7418 | 0.5489 | 0.78 / 0.49 |

---

## Usage (Week 5: Flagship Closed-Loop Real-Time Coach)

Run the full live pipeline (threaded webcam + MediaPipe 3D pose + MuJoCo twin + sliding-window Transformer + coaching HUD):

```powershell
# Live webcam + MuJoCo 3D viewer + coaching HUD
uv run python scripts/run_coach.py --mode webcam

# Focus rehabilitation on one arm (both, left, or right; cycle live with [A])
uv run python scripts/run_coach.py --mode webcam --active-arm right

# Optional flags: --no-twin, --record outputs/session.npz, --save-profile outputs/profile.json
uv run python scripts/run_coach.py --mode synthetic --no-display
uv run python scripts/run_coach.py --mode replay --input outputs/sample_reach.npz
```

Live coach hotkeys:
- `A` — Cycle active rehabilitation arm (`both` → `right` → `left`)
- `C` — Recalibrate 2-second neutral seated posture
- `R` — Toggle `.npz` session recording
- `Q` / `Esc` — Quit

---

## Robustness & Evaluation (Week 6 + Polish Pass)

Run the reproducible sensitivity, occlusion/wrist-swap stress, OOD physics-gating, and TRSPD live-parity suite (saves JSON + Markdown reports to `outputs/evaluations/`):

```powershell
uv run python scripts/eval_robustness.py
```

Key safeguards built into the live pipeline:
- **Temporal anti-swap & outlier stabilizer (`PoseLandmarkStabilizer`)**: corrects transient L/R wrist swaps during forearm crossing, damps impossible single-frame jumps with streak recovery, and sanitizes non-finite (`NaN`/`Inf`) sensor coordinates.
- **Occlusion-safe Differential IK**: zero-gates off-screen limbs, rescues in-frame self-occluded wrists behind the head, preserves bent elbows during wrist-only occlusion, widens cross-body adduction (`-38°`) / rotation (`±95°`), and applies branch-escape cooldown.
- **Confidence- & physics-gated coaching (`CoachingEngine`)**: pauses alerts during low-confidence dropouts, filters joint-load warnings to the active arm, and cross-checks AI softmax predictions against calibrated 3D `BiomechanicalMetrics` (`kinematic_gate_ratio=0.50`) to veto out-of-distribution false positives.

---

## Running Tests

```powershell
uv run pytest -v
```

---

## Roadmap

Track current progress, weekly deliverables, and experiment ablations in [ROADMAP.md](ROADMAP.md).

