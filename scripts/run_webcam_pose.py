"""Live webcam / video CLI for Week-1 3D upper-body pose and compensation telemetry."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from rehab_coach.config import load_config
from rehab_coach.vision.calibration import NeutralCalibrator
from rehab_coach.vision.landmarks import (
    UPPER_BODY_NAMES,
    BiomechanicalMetrics,
    compute_biomechanical_metrics,
)
from rehab_coach.vision.pose_estimator import MediaPipePoseEstimator
from rehab_coach.vision.visualizer import draw_pose_hud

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
        description="Run real-time 3D upper-body pose estimation and compensation telemetry."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--camera", type=int, default=None, help="Override camera device index.")
    parser.add_argument("--video", type=str, default=None, help="Optional video file path instead of webcam.")
    parser.add_argument("--record", type=str, default=None, help="Optional .npz output path to save session.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N processed frames.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV window.")
    return parser.parse_args()


def _metrics_to_row(m: BiomechanicalMetrics) -> list[float]:
    return [float(getattr(m, field)) for field in _METRIC_FIELDS]


def _save_recording(
    output_path: Path,
    timestamps: list[float],
    world_xyz_list: list[np.ndarray],
    visibility_list: list[np.ndarray],
    metrics_rows: list[list[float]],
    baseline_dict: dict[str, float] | None,
) -> None:
    if not timestamps:
        print("No pose frames recorded; skipping file write.")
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


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    source: int | str = args.video if args.video is not None else (
        args.camera if args.camera is not None else cfg.camera.device_id
    )
    is_webcam = args.video is None

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Could not open video source: {source}", file=sys.stderr)
        return 1

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)
        cap.set(cv2.CAP_PROP_FPS, cfg.camera.fps)

    calibrator = NeutralCalibrator(
        duration_sec=cfg.calibration.duration_sec,
        min_frames=cfg.calibration.min_frames,
    )

    recording_enabled = args.record is not None
    record_path = Path(args.record) if args.record else None
    rec_timestamps: list[float] = []
    rec_world_xyz: list[np.ndarray] = []
    rec_visibility: list[np.ndarray] = []
    rec_metrics: list[list[float]] = []

    latencies_ms: list[float] = []
    frame_count = 0
    t_start = time.perf_counter()
    prev_frame_t = t_start
    fps_ema = 0.0
    window_name = "Rehab Coach - Week 1 3D Pose"

    try:
        with MediaPipePoseEstimator(cfg.pose, cfg.filter) as estimator:
            while True:
                if args.max_frames is not None and frame_count >= args.max_frames:
                    break

                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if is_webcam and cfg.camera.flip_horizontal:
                    frame_bgr = cv2.flip(frame_bgr, 1)

                now = time.perf_counter()
                dt_loop = max(now - prev_frame_t, 1e-6)
                prev_frame_t = now
                inst_fps = 1.0 / dt_loop
                fps_ema = inst_fps if frame_count == 0 else (0.9 * fps_ema + 0.1 * inst_fps)

                if is_webcam:
                    timestamp_sec = now - t_start
                else:
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                    timestamp_sec = pos_msec / 1000.0 if pos_msec > 0.0 else (frame_count / max(cfg.camera.fps, 1))

                t_infer_0 = time.perf_counter()
                pose_frame = estimator.process_bgr(frame_bgr, timestamp_sec)
                infer_ms = (time.perf_counter() - t_infer_0) * 1000.0
                latencies_ms.append(infer_ms)

                metrics: BiomechanicalMetrics | None = None
                if pose_frame is not None:
                    calibrator.update(pose_frame)
                    metrics = compute_biomechanical_metrics(
                        pose_frame.world_xyz,
                        baseline=calibrator.baseline,
                    )
                    if recording_enabled:
                        rec_timestamps.append(pose_frame.timestamp_sec)
                        rec_world_xyz.append(pose_frame.world_xyz.copy())
                        rec_visibility.append(pose_frame.visibility.copy())
                        rec_metrics.append(_metrics_to_row(metrics))

                frame_count += 1

                if not args.no_display:
                    hud = draw_pose_hud(
                        frame_bgr=frame_bgr,
                        pose_frame=pose_frame,
                        metrics=metrics,
                        thresholds=cfg.thresholds,
                        fps=fps_ema,
                        latency_ms=infer_ms,
                        calibration_progress=calibrator.progress(timestamp_sec),
                        is_calibrated=calibrator.is_calibrated,
                        is_recording=recording_enabled,
                    )
                    cv2.imshow(window_name, hud)
                    key = cv2.waitKey(1) & 0xFF
                    if (
                        key in (ord("q"), ord("Q"), 27)
                        or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                    if key in (ord("c"), ord("C")):
                        calibrator.start(timestamp_sec)
                        estimator.reset_filters()
                        print("Recalibrating neutral posture...")
                    elif key in (ord("r"), ord("R")):
                        recording_enabled = not recording_enabled
                        if recording_enabled and record_path is None:
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            record_path = Path("outputs") / f"session_{stamp}.npz"
                        print(f"Recording {'ON' if recording_enabled else 'OFF'}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    total_sec = max(time.perf_counter() - t_start, 1e-6)
    if latencies_ms:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        print(
            f"Processed {frame_count} frames in {total_sec:.2f}s "
            f"({frame_count / total_sec:.1f} FPS) | "
            f"Pose latency mean={lat_arr.mean():.2f} ms, p95={np.percentile(lat_arr, 95):.2f} ms"
        )
    else:
        print("Processed 0 frames.")

    if record_path is not None and rec_timestamps:
        baseline_dict = asdict(calibrator.baseline) if calibrator.baseline is not None else None
        _save_recording(
            output_path=record_path,
            timestamps=rec_timestamps,
            world_xyz_list=rec_world_xyz,
            visibility_list=rec_visibility,
            metrics_rows=rec_metrics,
            baseline_dict=baseline_dict,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
