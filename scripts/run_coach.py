"""Flagship closed-loop real-time rehabilitation coach (Pose + MuJoCo Twin + AI + Coaching HUD)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from rehab_coach.app.capture import ThreadedCameraCapture
from rehab_coach.app.coaching import CoachingEngine, CoachingState
from rehab_coach.app.hud import draw_coach_hud
from rehab_coach.app.inference import PredictionResult, SlidingWindowClassifier
from rehab_coach.app.profiler import StageProfiler
from rehab_coach.config import AppConfig, load_config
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
    UPPER_BODY_NAMES,
    VALID_ACTIVE_ARMS,
    BiomechanicalMetrics,
    compute_biomechanical_metrics,
    is_tracking_confident,
)
from rehab_coach.vision.pose_estimator import MediaPipePoseEstimator

_JOINT_IDX = {name: i for i, name in enumerate(JOINT_NAMES)}
_METRIC_FIELDS: tuple[str, ...] = (
    "trunk_forward_lean_deg",
    "trunk_lateral_lean_deg",
    "trunk_rotation_deg",
    "left_shoulder_elevation_cm",
    "right_shoulder_elevation_cm",
    "left_elbow_flexion_deg",
    "right_elbow_flexion_deg",
    "left_shoulder_elevation_angle_deg",
    "right_shoulder_elevation_angle_deg",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run closed-loop Webcam-to-Digital-Twin stroke rehab coach."
    )
    parser.add_argument(
        "--mode",
        choices=("webcam", "video", "replay", "synthetic"),
        default="webcam",
        help="Input source mode.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override classifier checkpoint.")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    parser.add_argument("--camera", type=int, default=None, help="Override camera index.")
    parser.add_argument(
        "--active-arm",
        choices=VALID_ACTIVE_ARMS,
        default=None,
        help="Rehabilitation arm focus (both, left, or right).",
    )
    parser.add_argument("--input", type=Path, default=None, help="Video file or .npz recording.")
    parser.add_argument("--record", type=Path, default=None, help="Optional .npz output recording path.")
    parser.add_argument("--no-twin", action="store_true", help="Hide MuJoCo 3D viewer window.")
    parser.add_argument("--no-display", action="store_true", help="Headless benchmark mode.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument("--save-profile", type=Path, default=None, help="Save JSON profile report.")
    return parser.parse_args()


def _configure_viewer_camera(viewer: mujoco.viewer.Handle) -> None:
    viewer.cam.lookat[:] = [0.0, 0.0, 0.26]
    viewer.cam.distance = 1.45
    viewer.cam.elevation = -12.0
    viewer.cam.azimuth = 160.0


def _smooth_pulse(t: float, t0: float, t1: float) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    return float(np.sin(np.pi * (t - t0) / (t1 - t0)) ** 2)


def _generate_synthetic_coach_sequence(fps: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 6-second synthetic rehab sequence with forward lean, rotation, and hike."""
    model, data = load_upper_body_model()
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in TRACKED_SITE_NAMES]

    n_frames = 6 * fps
    timestamps = np.arange(n_frames, dtype=np.float64) / float(fps)
    landmarks = np.zeros((n_frames, 9, 3), dtype=np.float64)
    for i, t in enumerate(timestamps):
        q = np.zeros(model.nq, dtype=np.float64)
        if 1.0 <= t < 2.6:
            q[_JOINT_IDX["lumbar_flexion"]] = np.radians(28.0) * _smooth_pulse(t, 1.0, 2.6)
        elif 2.6 <= t < 4.2:
            q[_JOINT_IDX["lumbar_rotation"]] = np.radians(28.0) * _smooth_pulse(t, 2.6, 4.2)
        elif 4.2 <= t < 6.0:
            w = _smooth_pulse(t, 4.2, 6.0)
            q[_JOINT_IDX["right_clavicle_elevation"]] = np.radians(20.0) * w
            q[_JOINT_IDX["right_shoulder_abduction"]] = np.radians(75.0) * w

        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        pts = np.zeros((9, 3), dtype=np.float64)
        pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
        pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
        pts[IDX_NOSE] = [0.05, 0.0, 0.70]
        for k, sid in enumerate(site_ids):
            pts[TRACKED_LANDMARK_INDICES[k]] = data.site_xpos[sid]
        landmarks[i] = pts
    return timestamps, landmarks


def _save_recording(
    output_path: Path,
    timestamps: list[float],
    world_xyz_list: list[np.ndarray],
    visibility_list: list[np.ndarray],
    metrics_rows: list[list[float]],
    baseline_dict: dict[str, float] | None,
) -> None:
    if not timestamps:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        world_xyz=np.stack(world_xyz_list, axis=0),
        visibility=np.stack(visibility_list, axis=0),
        metrics=np.asarray(metrics_rows, dtype=np.float64),
        metric_names=np.asarray(_METRIC_FIELDS),
        joint_names=np.asarray(UPPER_BODY_NAMES),
        baseline_json=json.dumps(baseline_dict) if baseline_dict is not None else "",
    )
    print(f"Saved {len(timestamps)} frames to {output_path}")


def _save_profile(
    path: Path | None,
    mode: str,
    classifier: SlidingWindowClassifier,
    profiler: StageProfiler,
    coach: CoachingEngine,
    dropped_frames: int = 0,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": mode,
        "feature_set": classifier.feature_set,
        "window_size": classifier.window_size,
        "device": str(classifier.device),
        "dropped_frames": dropped_frames,
        "profiler": profiler.summary(),
        "coaching": coach.session_summary(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved profile report to {path}")


def _print_summary(mode: str, profiler: StageProfiler, coach: CoachingEngine, dropped_frames: int = 0) -> None:
    print(f"\n=== Closed-Loop Coach Summary ({mode}) ===")
    print(profiler.format_report())
    if dropped_frames:
        print(f"  dropped_camera_frames: {dropped_frames}")
    cs = coach.session_summary()
    paused_note = f" | Paused (low conf): {cs['paused_frames']}" if cs.get("paused_frames") else ""
    veto_note = f" | Vetoed OOD: {cs['vetoed_ood_frames']}" if cs.get("vetoed_ood_frames") else ""
    print(
        f"Active arm: {cs['active_arm']} | "
        f"Good form: {cs['good_form_ratio'] * 100:.1f}% "
        f"({cs['good_frames']}/{cs['calibrated_frames']} calibrated frames){paused_note}{veto_note} | "
        f"Alert episodes: {cs['alert_counts']}"
    )


def _run_offline_landmarks(
    mode: str,
    timestamps: np.ndarray,
    landmarks: np.ndarray,
    visibility: np.ndarray | None,
    baseline: CalibrationBaseline | None,
    twin: BiomechanicalTwin,
    classifier: SlidingWindowClassifier,
    coach: CoachingEngine,
    profiler: StageProfiler,
    max_frames: int | None,
    no_display: bool,
    no_twin: bool,
    save_profile_path: Path | None,
    active_arm: str = "both",
    min_tracking_visibility: float = 0.45,
) -> int:
    if baseline is not None:
        twin.rebuild_for_baseline(baseline)

    if max_frames is not None:
        timestamps = timestamps[:max_frames]
        landmarks = landmarks[:max_frames]
        if visibility is not None:
            visibility = visibility[:max_frames]

    show_viewer = (not no_display) and (not no_twin)
    viewer = mujoco.viewer.launch_passive(twin.model, twin.data) if show_viewer else None
    if viewer is not None:
        _configure_viewer_camera(viewer)

    try:
        t0_sim = float(timestamps[0]) if len(timestamps) > 0 else 0.0
        t0_wall = time.perf_counter()
        for i in range(len(timestamps)):
            if viewer is not None and not viewer.is_running():
                break

            t_frame0 = time.perf_counter()
            vis = visibility[i] if visibility is not None else None
            pts = landmarks[i]
            t_sim = float(timestamps[i])

            t1 = time.perf_counter()
            if viewer is not None:
                with viewer.lock():
                    _, id_res = twin.step(pts, t_sim, visibility=vis, active_arm=active_arm)
                viewer.sync()
            else:
                _, id_res = twin.step(pts, t_sim, visibility=vis, active_arm=active_arm)
            profiler.record("twin", (time.perf_counter() - t1) * 1000.0)

            metrics = compute_biomechanical_metrics(pts, baseline=baseline)
            tracking_ok = is_tracking_confident(
                vis, active_arm=active_arm, min_visibility=min_tracking_visibility
            )

            t2 = time.perf_counter()
            aligned = twin.align_world_xyz(pts)
            pred = classifier.update(aligned, id_res=id_res)
            coach.update(
                pred,
                metrics=metrics,
                id_res=id_res,
                is_calibrated=True,
                tracking_confident=tracking_ok,
            )
            profiler.record("infer", (time.perf_counter() - t2) * 1000.0)

            profiler.record("total", (time.perf_counter() - t_frame0) * 1000.0)
            profiler.tick_frame()

            if viewer is not None:
                sleep_s = (t0_wall + (t_sim - t0_sim)) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()

    _print_summary(mode, profiler, coach)
    _save_profile(save_profile_path, mode, classifier, profiler, coach)
    return 0


def _run_camera_or_video(
    args: argparse.Namespace,
    cfg: AppConfig,
    twin: BiomechanicalTwin,
    classifier: SlidingWindowClassifier,
    coach: CoachingEngine,
    profiler: StageProfiler,
    active_arm: str = "both",
) -> int:
    is_webcam = args.mode == "webcam"
    if not is_webcam and (args.input is None or not args.input.is_file()):
        print(f"ERROR: Valid --input video path required for --mode video.", file=sys.stderr)
        return 1

    cam_cap: ThreadedCameraCapture | None = None
    vid_cap: cv2.VideoCapture | None = None
    if is_webcam:
        dev_id = args.camera if args.camera is not None else cfg.camera.device_id
        try:
            cam_cap = ThreadedCameraCapture(
                device_id=dev_id,
                width=cfg.camera.width,
                height=cfg.camera.height,
                fps=cfg.camera.fps,
            ).start()
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    else:
        vid_cap = cv2.VideoCapture(str(args.input))
        if not vid_cap.isOpened():
            print(f"ERROR: Could not open video file {args.input}", file=sys.stderr)
            return 1

    calibrator = NeutralCalibrator(
        duration_sec=cfg.calibration.duration_sec,
        min_frames=cfg.calibration.min_frames,
    )
    recording_enabled = args.record is not None
    record_path: Path | None = args.record
    rec_ts: list[float] = []
    rec_xyz: list[np.ndarray] = []
    rec_vis: list[np.ndarray] = []
    rec_metrics: list[list[float]] = []

    window_name = "Rehab Coach - Closed-Loop Digital Twin"
    show_viewer = (not args.no_display) and (not args.no_twin)
    viewer = mujoco.viewer.launch_passive(twin.model, twin.data) if show_viewer else None
    if viewer is not None:
        _configure_viewer_camera(viewer)

    frame_count = 0
    last_pred: PredictionResult | None = None
    last_state: CoachingState | None = None
    last_overloads: dict[str, float] | None = None

    try:
        with MediaPipePoseEstimator(cfg.pose, cfg.filter) as estimator:
            while True:
                if args.max_frames is not None and frame_count >= args.max_frames:
                    break
                if viewer is not None and not viewer.is_running():
                    break

                t_frame0 = time.perf_counter()
                t_cap0 = t_frame0
                if is_webcam:
                    assert cam_cap is not None
                    ok, frame_bgr, ts = cam_cap.read(timeout_sec=2.0)
                else:
                    assert vid_cap is not None
                    ok, frame_bgr = vid_cap.read()
                    pos_msec = float(vid_cap.get(cv2.CAP_PROP_POS_MSEC))
                    ts = pos_msec / 1000.0 if pos_msec > 0.0 else (frame_count / max(cfg.camera.fps, 1))
                profiler.record("capture", (time.perf_counter() - t_cap0) * 1000.0)
                if not ok or frame_bgr is None:
                    break

                t_pose0 = time.perf_counter()
                pose_frame = estimator.process_bgr(frame_bgr, ts)
                profiler.record("pose", (time.perf_counter() - t_pose0) * 1000.0)

                metrics: BiomechanicalMetrics | None = None
                if pose_frame is not None:
                    was_calibrated = calibrator.is_calibrated
                    calibrator.update(pose_frame)
                    if (
                        not was_calibrated
                        and calibrator.is_calibrated
                        and calibrator.baseline is not None
                    ):
                        if viewer is not None:
                            with viewer.lock():
                                twin.rebuild_for_baseline(calibrator.baseline)
                            viewer.sync()
                        else:
                            twin.rebuild_for_baseline(calibrator.baseline)
                        classifier.reset()

                    metrics = compute_biomechanical_metrics(
                        pose_frame.world_xyz,
                        baseline=calibrator.baseline,
                    )

                    t_twin0 = time.perf_counter()
                    if viewer is not None:
                        with viewer.lock():
                            _, id_res = twin.step(
                                pose_frame.world_xyz,
                                pose_frame.timestamp_sec,
                                visibility=pose_frame.visibility,
                                active_arm=active_arm,
                            )
                        viewer.sync()
                    else:
                        _, id_res = twin.step(
                            pose_frame.world_xyz,
                            pose_frame.timestamp_sec,
                            visibility=pose_frame.visibility,
                            active_arm=active_arm,
                        )
                    profiler.record("twin", (time.perf_counter() - t_twin0) * 1000.0)
                    last_overloads = id_res.overload_by_region

                    tracking_ok = is_tracking_confident(
                        pose_frame.visibility,
                        active_arm=active_arm,
                        min_visibility=cfg.coach.min_tracking_visibility,
                    )

                    t_inf0 = time.perf_counter()
                    aligned_xyz = twin.align_world_xyz(pose_frame.world_xyz)
                    last_pred = classifier.update(aligned_xyz, id_res=id_res)
                    last_state = coach.update(
                        prediction=last_pred,
                        metrics=metrics,
                        id_res=id_res,
                        is_calibrated=calibrator.is_calibrated,
                        tracking_confident=tracking_ok,
                    )
                    profiler.record("infer", (time.perf_counter() - t_inf0) * 1000.0)

                    if recording_enabled:
                        rec_ts.append(pose_frame.timestamp_sec)
                        rec_xyz.append(pose_frame.world_xyz.copy())
                        rec_vis.append(pose_frame.visibility.copy())
                        rec_metrics.append([float(getattr(metrics, f)) for f in _METRIC_FIELDS])

                if not args.no_display:
                    t_ren0 = time.perf_counter()
                    hud = draw_coach_hud(
                        frame_bgr=frame_bgr,
                        pose_frame=pose_frame,
                        metrics=metrics,
                        thresholds=cfg.thresholds,
                        coaching_state=last_state,
                        prediction=last_pred,
                        twin_overloads=last_overloads,
                        fps=profiler.fps_ema,
                        stage_ms=profiler.last_ms,
                        calibration_progress=calibrator.progress(ts),
                        is_calibrated=calibrator.is_calibrated,
                        is_recording=recording_enabled,
                        mirror=is_webcam and cfg.camera.flip_horizontal,
                        show_record_hint=True,
                        active_arm=active_arm,
                    )
                    cv2.imshow(window_name, hud)
                    profiler.record("render", (time.perf_counter() - t_ren0) * 1000.0)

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
                        classifier.reset()
                        coach.reset()
                        if viewer is not None:
                            with viewer.lock():
                                twin.reset()
                            viewer.sync()
                        else:
                            twin.reset()
                        last_pred = None
                        last_state = None
                        last_overloads = None
                        print("Recalibrating neutral posture...")
                    elif key in (ord("a"), ord("A")):
                        order = ("both", "right", "left")
                        active_arm = order[(order.index(active_arm) + 1) % len(order)]
                        coach.set_active_arm(active_arm)
                        print(f"Active arm set to: {active_arm}")
                    elif key in (ord("r"), ord("R")):
                        recording_enabled = not recording_enabled
                        if recording_enabled and record_path is None:
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            record_path = Path("outputs") / f"session_{stamp}.npz"
                        print(f"Recording {'ON' if recording_enabled else 'OFF'}")

                profiler.record("total", (time.perf_counter() - t_frame0) * 1000.0)
                profiler.tick_frame()
                frame_count += 1
    except KeyboardInterrupt:
        pass
    finally:
        if cam_cap is not None:
            cam_cap.stop()
        if vid_cap is not None:
            vid_cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if viewer is not None:
            viewer.close()

    dropped = cam_cap.dropped_frames if cam_cap is not None else 0
    _print_summary(args.mode, profiler, coach, dropped_frames=dropped)
    _save_profile(args.save_profile, args.mode, classifier, profiler, coach, dropped_frames=dropped)

    if record_path is not None and rec_ts:
        baseline_dict = asdict(calibrator.baseline) if calibrator.baseline is not None else None
        _save_recording(record_path, rec_ts, rec_xyz, rec_vis, rec_metrics, baseline_dict)
    return 0


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    ckpt_path = args.checkpoint if args.checkpoint is not None else Path(cfg.coach.checkpoint_path)
    if not ckpt_path.is_file():
        print(f"ERROR: Classifier checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    device_spec = args.device if args.device is not None else cfg.coach.device
    classifier = SlidingWindowClassifier.from_checkpoint(
        checkpoint_path=ckpt_path,
        device=device_spec,
        target_arm_sum_m=cfg.coach.target_arm_sum_m,
    )
    print(
        f"Loaded classifier: {ckpt_path} "
        f"(features={classifier.feature_set}, window={classifier.window_size}, device={classifier.device})"
    )

    active_arm = args.active_arm if args.active_arm is not None else cfg.coach.active_arm
    twin = BiomechanicalTwin(cfg.twin)
    coach = CoachingEngine(
        class_names=classifier.class_names,
        prob_ema_alpha=cfg.coach.prob_ema_alpha,
        alert_prob_threshold=cfg.coach.alert_prob_threshold,
        clear_prob_threshold=cfg.coach.clear_prob_threshold,
        min_alert_frames=cfg.coach.min_alert_frames,
        overload_warn_threshold=cfg.coach.overload_warn_threshold,
        active_arm=active_arm,
        low_conf_clear_frames=cfg.coach.low_conf_clear_frames,
        thresholds=cfg.thresholds,
        kinematic_gate_ratio=cfg.coach.kinematic_gate_ratio,
    )
    profiler = StageProfiler()

    if args.mode == "synthetic":
        timestamps, landmarks = _generate_synthetic_coach_sequence(fps=30)
        return _run_offline_landmarks(
            mode="synthetic",
            timestamps=timestamps,
            landmarks=landmarks,
            visibility=None,
            baseline=None,
            twin=twin,
            classifier=classifier,
            coach=coach,
            profiler=profiler,
            max_frames=args.max_frames,
            no_display=args.no_display,
            no_twin=args.no_twin,
            save_profile_path=args.save_profile,
            active_arm=active_arm,
            min_tracking_visibility=cfg.coach.min_tracking_visibility,
        )

    if args.mode == "replay":
        if args.input is None or not args.input.is_file():
            print("ERROR: Valid --input .npz recording path required for --mode replay.", file=sys.stderr)
            return 1
        with np.load(args.input, allow_pickle=False) as archive:
            timestamps = archive["timestamps"].astype(np.float64)
            landmarks = archive["world_xyz"].astype(np.float64)
            visibility = archive["visibility"].astype(np.float64) if "visibility" in archive else None
            baseline_json = str(archive["baseline_json"]) if "baseline_json" in archive else ""
        baseline = CalibrationBaseline(**json.loads(baseline_json)) if baseline_json else None
        return _run_offline_landmarks(
            mode="replay",
            timestamps=timestamps,
            landmarks=landmarks,
            visibility=visibility,
            baseline=baseline,
            twin=twin,
            classifier=classifier,
            coach=coach,
            profiler=profiler,
            max_frames=args.max_frames,
            no_display=args.no_display,
            no_twin=args.no_twin,
            save_profile_path=args.save_profile,
            active_arm=active_arm,
            min_tracking_visibility=cfg.coach.min_tracking_visibility,
        )

    return _run_camera_or_video(args, cfg, twin, classifier, coach, profiler, active_arm=active_arm)


if __name__ == "__main__":
    raise SystemExit(main())
