"""Week-2 MuJoCo biomechanical digital twin demo (synthetic, .npz replay, and live webcam)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from rehab_coach.config import load_config
from rehab_coach.twin.model import (
    JOINT_NAMES,
    TRACKED_LANDMARK_INDICES,
    TRACKED_SITE_NAMES,
    load_upper_body_model,
)
from rehab_coach.twin.twin import BiomechanicalTwin
from rehab_coach.vision.calibration import CalibrationBaseline, NeutralCalibrator
from rehab_coach.vision.landmarks import (
    IDX_LEFT_HIP,
    IDX_NOSE,
    IDX_RIGHT_HIP,
    compute_biomechanical_metrics,
)
from rehab_coach.vision.pose_estimator import MediaPipePoseEstimator
from rehab_coach.vision.visualizer import draw_pose_hud

_JOINT_IDX = {name: i for i, name in enumerate(JOINT_NAMES)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Week-2 MuJoCo biomechanical twin (synthetic, replay, or webcam)."
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "replay", "webcam"),
        default="synthetic",
        help="Execution mode.",
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--input", type=str, default=None, help="Input .npz recording for replay mode.")
    parser.add_argument("--camera", type=int, default=None, help="Override camera device index.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without viewer windows.")
    return parser.parse_args()


def _smooth_pulse(t: float, t0: float, t1: float) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    phase = (t - t0) / (t1 - t0)
    return float(np.sin(np.pi * phase) ** 2)


def _configure_viewer_camera(viewer: mujoco.viewer.Handle) -> None:
    viewer.cam.lookat[:] = [0.0, 0.0, 0.26]
    viewer.cam.distance = 1.45
    viewer.cam.elevation = -12.0
    viewer.cam.azimuth = 160.0


def _generate_synthetic_sequence(
    fps: int = 30,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate a 6-second synthetic upper-body compensation sequence via forward kinematics."""
    model, data = load_upper_body_model()
    site_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in TRACKED_SITE_NAMES
    ]

    n_frames = 6 * fps
    timestamps = np.arange(n_frames, dtype=np.float64) / float(fps)
    landmarks = np.zeros((n_frames, 9, 3), dtype=np.float64)
    phases: list[str] = []

    for i, t in enumerate(timestamps):
        q = np.zeros(model.nq, dtype=np.float64)
        if t < 1.0:
            phases.append("neutral")
        elif t < 2.2:
            phases.append("forward_lean")
            q[_JOINT_IDX["lumbar_flexion"]] = np.radians(25.0) * _smooth_pulse(t, 1.0, 2.2)
        elif t < 3.4:
            phases.append("lateral_lean")
            q[_JOINT_IDX["lumbar_lateral_bend"]] = np.radians(20.0) * _smooth_pulse(t, 2.2, 3.4)
        elif t < 4.6:
            phases.append("right_shoulder_hike")
            q[_JOINT_IDX["right_clavicle_elevation"]] = np.radians(18.0) * _smooth_pulse(t, 3.4, 4.6)
        else:
            phases.append("right_arm_abduction")
            w = _smooth_pulse(t, 4.6, 6.0)
            q[_JOINT_IDX["right_shoulder_abduction"]] = np.radians(90.0) * w
            q[_JOINT_IDX["right_elbow_flexion"]] = np.radians(25.0) * w

        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        pts = np.zeros((9, 3), dtype=np.float64)
        pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
        pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
        pts[IDX_NOSE] = [0.05, 0.0, 0.70]
        for k, sid in enumerate(site_ids):
            pts[TRACKED_LANDMARK_INDICES[k]] = data.site_xpos[sid]
        landmarks[i] = pts

    return timestamps, landmarks, phases


def _run_synthetic(twin: BiomechanicalTwin, max_frames: int | None, no_display: bool) -> int:
    timestamps, landmarks, phases = _generate_synthetic_sequence(fps=30)
    if max_frames is not None:
        timestamps = timestamps[:max_frames]
        landmarks = landmarks[:max_frames]
        phases = phases[:max_frames]

    ik_errors_mm: list[float] = []
    step_ms: list[float] = []
    phase_peaks: dict[str, dict[str, float]] = {}

    viewer = None if no_display else mujoco.viewer.launch_passive(twin.model, twin.data)
    if viewer is not None:
        _configure_viewer_camera(viewer)
    try:
        t_wall0 = time.perf_counter()
        for idx, (t_sim, pts, phase) in enumerate(zip(timestamps, landmarks, phases)):
            if viewer is not None and not viewer.is_running():
                break

            t0 = time.perf_counter()
            if viewer is not None:
                with viewer.lock():
                    ik_res, id_res = twin.step(pts, float(t_sim))
                viewer.sync()
            else:
                ik_res, id_res = twin.step(pts, float(t_sim))
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            ik_errors_mm.append(ik_res.mean_error_m * 1000.0)

            bucket = phase_peaks.setdefault(
                phase,
                {
                    "lumbar_flex": 0.0,
                    "lumbar_lat": 0.0,
                    "r_clav": 0.0,
                    "r_abd": 0.0,
                    "max_overload": 0.0,
                },
            )
            bucket["lumbar_flex"] = max(bucket["lumbar_flex"], abs(id_res.torque_by_joint["lumbar_flexion"]))
            bucket["lumbar_lat"] = max(bucket["lumbar_lat"], abs(id_res.torque_by_joint["lumbar_lateral_bend"]))
            bucket["r_clav"] = max(bucket["r_clav"], abs(id_res.torque_by_joint["right_clavicle_elevation"]))
            bucket["r_abd"] = max(bucket["r_abd"], abs(id_res.torque_by_joint["right_shoulder_abduction"]))
            bucket["max_overload"] = max(bucket["max_overload"], id_res.max_overload)

            if viewer is not None:
                target_wall = t_wall0 + float(t_sim)
                sleep_s = target_wall - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()

    if ik_errors_mm:
        err_arr = np.asarray(ik_errors_mm, dtype=np.float64)
        ms_arr = np.asarray(step_ms, dtype=np.float64)
        print(
            f"Synthetic twin ({len(ik_errors_mm)} frames) | "
            f"Mean IK error={err_arr.mean():.2f} mm (max={err_arr.max():.2f} mm) | "
            f"IK+ID latency mean={ms_arr.mean():.2f} ms, p95={np.percentile(ms_arr, 95):.2f} ms"
        )
        for phase, stats in phase_peaks.items():
            print(
                f"  [{phase:20s}] peak |lumbar_flex|={stats['lumbar_flex']:5.1f} Nm, "
                f"|lumbar_lat|={stats['lumbar_lat']:5.1f} Nm, "
                f"|r_clav|={stats['r_clav']:5.1f} Nm, "
                f"|r_abd|={stats['r_abd']:5.1f} Nm, "
                f"max_overload={stats['max_overload']:.2f}x"
            )
    return 0


def _run_replay(
    twin: BiomechanicalTwin,
    input_path: str | None,
    max_frames: int | None,
    no_display: bool,
) -> int:
    if not input_path:
        print("ERROR: --input <.npz path> is required for replay mode.", file=sys.stderr)
        return 1

    npz_path = Path(input_path)
    if not npz_path.is_file():
        print(f"ERROR: Recording not found: {npz_path}", file=sys.stderr)
        return 1

    with np.load(npz_path, allow_pickle=False) as archive:
        timestamps = archive["timestamps"].astype(np.float64)
        world_xyz = archive["world_xyz"].astype(np.float64)
        visibility = archive["visibility"].astype(np.float64) if "visibility" in archive else None
        baseline_json = str(archive["baseline_json"]) if "baseline_json" in archive else ""

    if baseline_json:
        baseline = CalibrationBaseline(**json.loads(baseline_json))
        twin.rebuild_for_baseline(baseline)

    if max_frames is not None:
        timestamps = timestamps[:max_frames]
        world_xyz = world_xyz[:max_frames]
        if visibility is not None:
            visibility = visibility[:max_frames]

    ik_errors_mm: list[float] = []
    step_ms: list[float] = []
    max_overload = 0.0

    viewer = None if no_display else mujoco.viewer.launch_passive(twin.model, twin.data)
    if viewer is not None:
        _configure_viewer_camera(viewer)
    try:
        t0_sim = float(timestamps[0]) if len(timestamps) > 0 else 0.0
        t0_wall = time.perf_counter()
        for i in range(len(timestamps)):
            if viewer is not None and not viewer.is_running():
                break

            vis = visibility[i] if visibility is not None else None
            t_start = time.perf_counter()
            if viewer is not None:
                with viewer.lock():
                    ik_res, id_res = twin.step(world_xyz[i], float(timestamps[i]), visibility=vis)
                viewer.sync()
            else:
                ik_res, id_res = twin.step(world_xyz[i], float(timestamps[i]), visibility=vis)

            step_ms.append((time.perf_counter() - t_start) * 1000.0)
            ik_errors_mm.append(ik_res.mean_error_m * 1000.0)
            max_overload = max(max_overload, id_res.max_overload)

            if viewer is not None:
                sleep_s = (t0_wall + (float(timestamps[i]) - t0_sim)) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()

    if ik_errors_mm:
        err_arr = np.asarray(ik_errors_mm, dtype=np.float64)
        ms_arr = np.asarray(step_ms, dtype=np.float64)
        print(
            f"Replayed {len(ik_errors_mm)} frames from {npz_path.name} | "
            f"Mean IK error={err_arr.mean():.2f} mm | "
            f"IK+ID latency mean={ms_arr.mean():.2f} ms, p95={np.percentile(ms_arr, 95):.2f} ms | "
            f"Peak overload={max_overload:.2f}x"
        )
    return 0


def _run_webcam(
    cfg_path: str,
    twin: BiomechanicalTwin,
    camera_override: int | None,
    max_frames: int | None,
    no_display: bool,
) -> int:
    cfg = load_config(cfg_path)
    device_id = camera_override if camera_override is not None else cfg.camera.device_id
    cap = cv2.VideoCapture(device_id)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera device {device_id}", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.camera.fps)

    calibrator = NeutralCalibrator(
        duration_sec=cfg.calibration.duration_sec,
        min_frames=cfg.calibration.min_frames,
    )
    window_name = "Rehab Coach - Week 2 Webcam + MuJoCo Twin"
    viewer = None if no_display else mujoco.viewer.launch_passive(twin.model, twin.data)
    if viewer is not None:
        _configure_viewer_camera(viewer)

    pose_ms_list: list[float] = []
    twin_ms_list: list[float] = []
    last_id_res = None
    frame_count = 0
    t_start = time.perf_counter()
    prev_t = t_start
    fps_ema = 0.0

    try:
        with MediaPipePoseEstimator(cfg.pose, cfg.filter) as estimator:
            while True:
                if max_frames is not None and frame_count >= max_frames:
                    break
                if viewer is not None and not viewer.is_running():
                    break

                ok, frame_bgr = cap.read()
                if not ok:
                    break

                now = time.perf_counter()
                dt_loop = max(now - prev_t, 1e-6)
                prev_t = now
                inst_fps = 1.0 / dt_loop
                fps_ema = inst_fps if frame_count == 0 else (0.9 * fps_ema + 0.1 * inst_fps)
                ts = now - t_start

                t0 = time.perf_counter()
                pose_frame = estimator.process_bgr(frame_bgr, ts)
                pose_ms = (time.perf_counter() - t0) * 1000.0
                pose_ms_list.append(pose_ms)

                metrics = None
                if pose_frame is not None:
                    was_calibrated = calibrator.is_calibrated
                    calibrator.update(pose_frame)
                    if not was_calibrated and calibrator.is_calibrated and calibrator.baseline is not None:
                        if viewer is not None:
                            with viewer.lock():
                                twin.rebuild_for_baseline(calibrator.baseline)
                            viewer.sync()
                        else:
                            twin.rebuild_for_baseline(calibrator.baseline)

                    metrics = compute_biomechanical_metrics(
                        pose_frame.world_xyz,
                        baseline=calibrator.baseline,
                    )

                    t1 = time.perf_counter()
                    if viewer is not None:
                        with viewer.lock():
                            _, last_id_res = twin.step(
                                pose_frame.world_xyz,
                                pose_frame.timestamp_sec,
                                visibility=pose_frame.visibility,
                            )
                        viewer.sync()
                    else:
                        _, last_id_res = twin.step(
                            pose_frame.world_xyz,
                            pose_frame.timestamp_sec,
                            visibility=pose_frame.visibility,
                        )
                    twin_ms_list.append((time.perf_counter() - t1) * 1000.0)

                frame_count += 1
                if not no_display:
                    hud = draw_pose_hud(
                        frame_bgr=frame_bgr,
                        pose_frame=pose_frame,
                        metrics=metrics,
                        thresholds=cfg.thresholds,
                        fps=fps_ema,
                        latency_ms=pose_ms,
                        calibration_progress=calibrator.progress(ts),
                        is_calibrated=calibrator.is_calibrated,
                        is_recording=False,
                        mirror=cfg.camera.flip_horizontal,
                        twin_overloads=(
                            last_id_res.overload_by_region
                            if pose_frame is not None and last_id_res is not None
                            else None
                        ),
                        show_record_hint=False,
                    )
                    cv2.imshow(window_name, hud)
                    key = cv2.waitKey(1) & 0xFF
                    if (
                        key in (ord("q"), ord("Q"), 27)
                        or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                    if key in (ord("c"), ord("C")):
                        calibrator.start(ts)
                        estimator.reset_filters()
                        twin.clear_alignment()
                        if viewer is not None:
                            with viewer.lock():
                                twin.reset()
                            viewer.sync()
                        else:
                            twin.reset()
                        last_id_res = None
                        print("Recalibrating neutral posture...")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not no_display:
            cv2.destroyAllWindows()
        if viewer is not None:
            viewer.close()

    total_s = max(time.perf_counter() - t_start, 1e-6)
    pose_mean = float(np.mean(pose_ms_list)) if pose_ms_list else 0.0
    twin_mean = float(np.mean(twin_ms_list)) if twin_ms_list else 0.0
    print(
        f"Webcam + Twin ({frame_count} frames in {total_s:.2f}s, {frame_count / total_s:.1f} FPS) | "
        f"Pose mean={pose_mean:.2f} ms | IK+ID mean={twin_mean:.2f} ms"
    )
    return 0


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    twin = BiomechanicalTwin(cfg.twin)

    if args.mode == "synthetic":
        return _run_synthetic(twin, args.max_frames, args.no_display)
    if args.mode == "replay":
        return _run_replay(twin, args.input, args.max_frames, args.no_display)
    return _run_webcam(args.config, twin, args.camera, args.max_frames, args.no_display)


if __name__ == "__main__":
    raise SystemExit(main())
