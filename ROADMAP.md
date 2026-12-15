# Project Roadmap & Progress Checklist

## Project Snapshot

- **Project:** Physics-Informed Webcam-to-Digital-Twin Coach for Upper-Limb Stroke Rehabilitation
- **Target Balance:** 60% Industry/Robotics Internships · 40% AI & Healthcare Research Labs
- **Timeline:** 8 Weeks
- **Clinical Scope:** Seated upper-limb rehabilitation (reaching, shoulder flexion, shoulder abduction) detecting **trunk lean**, **trunk rotation**, and **shoulder elevation**
- **Repository:** [GitHub — Physics-Informed-Webcam-to-Digital-Twin-Coach-for-Upper-Limb-Stroke-Rehabilitation](https://github.com/HAT3086/Physics-Informed-Webcam-to-Digital-Twin-Coach-for-Upper-Limb-Stroke-Rehabilitation.git)
- **Verified Local Environment:** `uv 0.13.13` · Python `3.12.16` · `torch 2.14.1+cu126` (`NVIDIA GeForce RTX 4060 Laptop GPU`) · `mujoco 4.1.0` · `mediapipe 1.3.0` · `opencv-python 5.1.0` · `scipy 1.18.1`

---

## System Architecture

```mermaid
flowchart LR
    Cam["Webcam BGR Stream"] --> MP["MediaPipe 3D Pose + One-Euro Filter + 2s Calibration"]
    MP --> Twin["MuJoCo Differential IK + mj_inverse Joint Torques"]
    MP --> Clf["PyTorch TCN / Transformer (TRSPD)"]
    Twin -->|"Physics-Informed Torque Features"| Clf
    Twin --> View["Live Joint-Load Twin Viewer"]
    Clf --> HUD["Live HUD & Compensation Alerts"]
```

---

## Status Dashboard

| Phase / Week | Focus | Status | Key Verification / Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0 & Week 1** | `uv` Python 3.12 env + Live 3D Pose & Calibration | **Done** | `10/10` unit tests passing; `origin/main` synced at `7c76274` |
| **Week 2** | MuJoCo Anatomical Twin, Differential IK & `mj_inverse` | **Done** | Merged to `main` (`eb77f98`); synthetic IK `0.13 mm`, `0.32 ms/frame` |
| **Week 3** | TRSPD Clinical Dataset Ingestion & Physics Features | **Done (ready for push)** | `27/27` tests passing; `19` subjects / `149` trials / `70,845` frames (`mean IK=37.79 mm`) |
| **Week 4** | PyTorch TCN / Transformer & 3-Way Ablation | **Next** | Cross-subject F1, AUROC, and latency comparison table |
| **Week 5** | Closed-Loop Real-Time Integration | Pending | End-to-end live loop at `>= 25–30 FPS` (`< 40 ms/frame`) |
| **Week 6** | Robustness, Calibration & Testing Polish | Pending | Left/right arm support, occlusion gating, expanded test suite |
| **Weeks 7–8** | Benchmarks, Demo Video & CV Packaging | Pending | Side-by-side demo recording, ablation README, final CV bullets |

---

## Detailed Phase-by-Phase Checklist

### Phase 0 & Week 1 — Environment & Live 3D Pose Pipeline
- [x] Clone GitHub repo & set up isolated `uv` Python 3.12 CUDA environment (`torch 2.14.1+cu126`, RTX 4060 verified)
- [x] Implement canonical right-handed Z-up upper-body landmark extraction & metrics ([landmarks.py](src/rehab_coach/vision/landmarks.py))
- [x] Implement vectorized One-Euro kinematic filter ([filtering.py](src/rehab_coach/vision/filtering.py))
- [x] Implement 2-second neutral seated calibration ([calibration.py](src/rehab_coach/vision/calibration.py))
- [x] Implement MediaPipe Pose Landmarker `VIDEO` wrapper & live OpenCV HUD/recorder ([pose_estimator.py](src/rehab_coach/vision/pose_estimator.py), [run_webcam_pose.py](scripts/run_webcam_pose.py))
- [x] Unit tests (`10/10` passing) & headless webcam smoke test (`mean=17.32 ms`, `p95=26.25 ms`)
- [x] User live-window check & `git push origin main` (`7c76274`)

### Week 2 — MuJoCo Anatomical Twin, Differential IK & Inverse Dynamics
- [x] Build seated upper-body anatomical MuJoCo MJCF ([model.py](src/rehab_coach/twin/model.py): pelvis base, lumbar flexion/lateral-bend/rotation, shoulder elevation/glenohumeral, elbow) with Winter (2009) segment masses/inertias
- [x] Implement Damped Least-Squares Jacobian Differential IK tracker ([ik.py](src/rehab_coach/twin/ik.py)) retargeting canonical 3D landmarks -> `qpos`
- [x] Implement smoothed `qvel`/`qacc` estimation & `mujoco.mj_inverse` generalized torque computation ([dynamics.py](src/rehab_coach/twin/dynamics.py))
- [x] Build live MuJoCo twin viewer coloring joints by normalized torque overload + synthetic/replay/webcam demo CLI ([twin.py](src/rehab_coach/twin/twin.py), [run_twin_demo.py](scripts/run_twin_demo.py))
- [x] Unit tests verifying IK convergence and monotonic lumbar/shoulder torque increase under synthetic lean/hike motions ([test_twin_ik.py](tests/test_twin_ik.py), [test_twin_dynamics.py](tests/test_twin_dynamics.py))
- [x] User interactive MuJoCo viewer check & `git push origin feat/week2-mujoco-twin` (merged in `eb77f98`)

### Week 3 — Clinical Dataset Ingestion (TRSPD) & Physics Feature Pipeline
- [x] Download & parse **Toronto Rehab Stroke Pose Dataset (TRSPD)** ([download_trspd.py](scripts/download_trspd.py), [trspd.py](src/rehab_coach/data/trspd.py): 19 subjects, 149 trials, 70,845 frames, 1-indexed `{1..4}` label mapping)
- [x] Map Kinect upper-body skeleton joints into canonical Z-up pelvis-centered frame with rigid arm-sum de-normalization (`DEFAULT_ARM_SUM_M = 1.08`) + subject-disjoint GroupKFold & LOSO split manifest ([splits.py](src/rehab_coach/data/splits.py))
- [x] Run offline MuJoCo IK + `mj_inverse` over all TRSPD trajectories and cache feature tensors (`data/processed/trspd`, [features.py](src/rehab_coach/data/features.py), [extract_trspd_features.py](scripts/extract_trspd_features.py), [test_trspd_data.py](tests/test_trspd_data.py))
- [ ] User review & `git push -u origin feat/week3-trspd-data`

### Week 4 — PyTorch Temporal Models & Physics-Informed Ablation
- [ ] Implement PyTorch **TCN** and lightweight **Time-Series Transformer** for multi-label compensation detection (trunk lean, trunk rotation, shoulder elevation)
- [ ] Run Leave-One-Subject-Out / GroupKFold cross-validation
- [ ] Run 3-way ablation study (Raw 3D keypoints vs. IK kinematics vs. IK kinematics + MuJoCo inverse-dynamics torques) and record F1, AUROC, and inference latency

### Week 5 — Closed-Loop Real-Time Integration
- [ ] Connect live webcam -> One-Euro -> MuJoCo IK/`mj_inverse` -> sliding-window PyTorch inference -> live compensation alerts & coaching cues
- [ ] Optimize threading/queueing to hit `>= 25–30 FPS` (`< 40 ms/frame`) end-to-end

### Week 6 — Robustness, Calibration & Testing Polish
- [ ] Left/right active arm selection, occlusion/confidence gating, and camera angle/distance sensitivity checks
- [ ] Expand automated test suite and reproducible evaluation CLI scripts

### Weeks 7–8 — Benchmarks, Demo Media & CV Packaging
- [ ] Optional stretch benchmark: MediaPipe Pose Landmarker vs. RTMPose3D (ONNX Runtime GPU)
- [ ] Record 45-second side-by-side webcam + MuJoCo digital twin demo video / GIFs
- [ ] Finalize README with architecture diagram, quantitative ablation table, and verified CV bullets

---

## Research Ablation Tracker (Populated in Week 4)

| Model | Input Features | Macro-F1 | AUROC | Inference Latency (ms) |
| :--- | :--- | :---: | :---: | :---: |
| TCN | Raw 3D Keypoints (`world_xyz`) | — | — | — |
| TCN | IK Kinematics (`qpos`, `qvel`) | — | — | — |
| TCN | IK Kinematics + MuJoCo Torques (`qfrc_inverse`) | — | — | — |
| Transformer | Raw 3D Keypoints (`world_xyz`) | — | — | — |
| Transformer | IK Kinematics (`qpos`, `qvel`) | — | — | — |
| Transformer | IK Kinematics + MuJoCo Torques (`qfrc_inverse`) | — | — | — |

---

## Quick Command Cheat Sheet

```powershell
# Add uv to PATH in a new PowerShell session (if not yet added globally)
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

# Sync dependencies
uv sync

# Run unit tests
uv run pytest -v

# Run live webcam pose pipeline & save a sample recording for Week 2
uv run python scripts/run_webcam_pose.py --record outputs/sample_reach.npz

# Run Week-2 MuJoCo digital twin demos (synthetic, .npz replay, or live webcam+twin)
uv run python scripts/run_twin_demo.py --mode synthetic
uv run python scripts/run_twin_demo.py --mode replay --input outputs/sample_reach.npz
uv run python scripts/run_twin_demo.py --mode webcam

# Run Week-3 TRSPD download and offline MuJoCo physics extraction
uv run python scripts/download_trspd.py
uv run python scripts/extract_trspd_features.py

# Push feature branch to GitHub
git push -u origin feat/week3-trspd-data
```
