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
| **Week 3** | TRSPD Clinical Dataset Ingestion & Physics Features | **Done** | Merged to `main` (`d34712e`); `19` subjects / `149` trials / `70,845` frames (`mean IK=37.79 mm`) |
| **Week 4** | PyTorch TCN / Transformer & 3-Way Ablation | **Done** | Merged to `main` (`b0a90b0`); best OOF Macro-F1 `0.5871` (`transformer + raw_xyz`), `Macro-AUROC 0.8183` (`tcn + raw_xyz`) |
| **Week 5** | Closed-Loop Real-Time Integration | **Done** | Merged to `main` (`790310d`); `44/44` tests passing; nose-touch & behind-head fixes verified |
| **Week 6** | Robustness, Arm-Crossing Stability & Eval CLI | **Done** | Merged to `main` (`e76c455`); `51/51` tests passing; swap step `71.0° -> 5.1°`, TRSPD parity `2.38e-07` |
| **Polish & QA Pass** | Physics-Gated OOD Alerts, Config/NaN Hardening & CLI Tests | **Done (ready for push)** | `57/57` tests passing; OOD behind-head lean veto `0` false alerts; shoulder ref tuned `22 -> 26 Nm` |
| **Weeks 7–8** | Benchmarks, Demo Video & CV Packaging | **Next** | Optional RTMPose3D benchmark, 45s side-by-side demo recording, final CV bullets |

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
- [x] User review & `git push -u origin feat/week3-trspd-data` (merged in `d34712e`)

### Week 4 — PyTorch Temporal Models & Physics-Informed Ablation
- [x] Implement PyTorch causal **TCN** ([tcn.py](src/rehab_coach/models/tcn.py)), lightweight Pre-LN **Transformer** ([transformer.py](src/rehab_coach/models/transformer.py)), causal sliding-window dataset with GPU `TensorWindowBatcher` ([dataset.py](src/rehab_coach/models/dataset.py)), and pure-NumPy/SciPy metrics ([metrics.py](src/rehab_coach/models/metrics.py))
- [x] Implement subject-disjoint cross-validation trainer, `bfloat16` AMP training loop, checkpointing, and unit tests ([trainer.py](src/rehab_coach/models/trainer.py), [train_model.py](scripts/train_model.py), [test_models.py](tests/test_models.py))
- [x] Run full 2 × 3 ablation study on `group_kfold_5` ([run_ablation.py](scripts/run_ablation.py)), log Macro-F1 / Macro-AUROC / Stroke Any-Comp AUROC / latency, and export best checkpoint (`models/rehab_classifier_best.pth`)
- [x] User review & `git push -u origin feat/week4-temporal-models` (merged in `b0a90b0`)

### Week 5 — Closed-Loop Real-Time Integration
- [x] Connect live webcam -> One-Euro -> MuJoCo IK/`mj_inverse` -> sliding-window PyTorch inference -> hysteresis coaching cues & HUD ([inference.py](src/rehab_coach/app/inference.py), [coaching.py](src/rehab_coach/app/coaching.py), [hud.py](src/rehab_coach/app/hud.py), [run_coach.py](scripts/run_coach.py))
- [x] Decouple webcam I/O via 1-slot threaded reader + per-stage latency profiler ([capture.py](src/rehab_coach/app/capture.py), [profiler.py](src/rehab_coach/app/profiler.py), [test_app_coach.py](tests/test_app_coach.py)): webcam `pose=17.33 ms`, `twin=1.32 ms`, `infer=1.04 ms`, `total=32.56 ms` (`30.7 FPS` steady-state); synthetic `712.3 FPS`
- [x] User interactive live-coach test & `git push -u origin feat/week5-realtime-coach` (merged in `790310d`)

### Week 6 — Robustness, Calibration & Testing Polish
- [x] Add temporal anti-swap & outlier-jump stabilizer ([stabilizer.py](src/rehab_coach/vision/stabilizer.py)) + wider cross-body adduction (`-38°`) / rotation (`±95°`) & IK branch-escape cooldown ([model.py](src/rehab_coach/twin/model.py), [ik.py](src/rehab_coach/twin/ik.py)): crossed-arm swap step `71.0° -> 5.1°`, overload `1.28x -> 0.44x`
- [x] Add left/right/both active-arm mode (`--active-arm`, `[A]` hotkey), confidence-gated coaching pause & inactive-arm load filtering ([landmarks.py](src/rehab_coach/vision/landmarks.py), [coaching.py](src/rehab_coach/app/coaching.py), [hud.py](src/rehab_coach/app/hud.py), [run_coach.py](scripts/run_coach.py))
- [x] Add reproducible robustness & TRSPD live-parity evaluation CLI ([robustness.py](src/rehab_coach/eval/robustness.py), [eval_robustness.py](scripts/eval_robustness.py)) + expanded test suite ([test_robustness.py](tests/test_robustness.py), `51/51` passing)
- [x] User interactive webcam test (crossed arms, `--active-arm left|right`, `[A]` hotkey) & `git push -u origin feat/week6-robustness` (merged in `e76c455`)

### Polish & Quality Testing Pass
- [x] Add config validation (`validate_config`), shoulder torque ref calibration (`22.0 -> 26.0 Nm`), and `kinematic_gate_ratio=0.50` physics-consistent OOD alert gating ([config.py](src/rehab_coach/config.py), [coaching.py](src/rehab_coach/app/coaching.py), [run_coach.py](scripts/run_coach.py))
- [x] Harden `NaN`/`Inf` sensor sanitization in stabilizer & IK, dim inactive-arm load bars in HUD, and complete `vision/__init__.py` exports ([stabilizer.py](src/rehab_coach/vision/stabilizer.py), [ik.py](src/rehab_coach/twin/ik.py), [hud.py](src/rehab_coach/app/hud.py), [__init__.py](src/rehab_coach/vision/__init__.py))
- [x] Add OOD lean veto check to [robustness.py](src/rehab_coach/eval/robustness.py) + end-to-end CLI/edge-case integration suite ([test_cli_integration.py](tests/test_cli_integration.py)) + updated [README.md](README.md)
- [ ] User review & `git push -u origin feat/week6-robustness`

### Weeks 7–8 — Benchmarks, Demo Media & CV Packaging
- [ ] Optional stretch benchmark: MediaPipe Pose Landmarker vs. RTMPose3D (ONNX Runtime GPU)
- [ ] Record 45-second side-by-side webcam + MuJoCo digital twin demo video / GIFs
- [ ] Finalize README with architecture diagram, quantitative ablation table, and verified CV bullets

---

## Research Ablation Tracker (Week 4 — `group_kfold_5`, 25 epochs, CUDA)

| Model | Input Features | OOF Macro-F1 | OOF Macro-AUROC | Stroke Any-Comp AUROC | Latency GPU / CPU (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TCN | Raw 3D Keypoints (`world_xyz`, 27d) | 0.5722 | **0.8183** | 0.6107 | 1.63 / 1.52 |
| TCN | IK Kinematics (`qpos`, `qvel`, 26d) | 0.5721 | 0.7954 | **0.6294** | 1.60 / 1.71 |
| TCN | IK Kinematics + MuJoCo Torques (`qfrc_inverse`, 39d) | 0.5642 | 0.7829 | 0.5807 | 1.59 / 1.53 |
| Transformer | Raw 3D Keypoints (`world_xyz`, 27d) | **0.5871** | 0.7939 | 0.6118 | **0.77 / 0.47** |
| Transformer | IK Kinematics (`qpos`, `qvel`, 26d) | 0.5545 | 0.7651 | 0.6043 | 0.79 / 0.51 |
| Transformer | IK Kinematics + MuJoCo Torques (`qfrc_inverse`, 39d) | 0.5462 | 0.7418 | 0.5489 | 0.78 / 0.49 |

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

# Run Week-4 full 2x3 ablation and single-model trainer
uv run python -u scripts/run_ablation.py
uv run python scripts/train_model.py --model tcn --features raw_xyz --split group_kfold_5

# Run Week-5 flagship closed-loop coach (webcam, video, .npz replay, or synthetic)
uv run python scripts/run_coach.py --mode webcam
uv run python scripts/run_coach.py --mode webcam --active-arm right
uv run python scripts/run_coach.py --mode synthetic --no-display

# Run Week-6 reproducible robustness & TRSPD live-parity evaluation
uv run python scripts/eval_robustness.py

# Push feature branch to GitHub
git push -u origin feat/week6-robustness
```
