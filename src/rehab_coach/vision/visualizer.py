"""OpenCV HUD overlay for live 3D pose telemetry and compensation alerts."""

from __future__ import annotations

import cv2
import numpy as np

from rehab_coach.config import ThresholdConfig
from rehab_coach.vision.landmarks import (
    UPPER_BODY_EDGES,
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
)

_COLOR_OK = (80, 220, 120)       # green (BGR)
_COLOR_WARN = (0, 180, 255)      # amber (BGR)
_COLOR_ALERT = (60, 70, 245)     # red (BGR)
_COLOR_TEXT = (240, 245, 250)
_COLOR_MUTED = (170, 180, 190)


def _metric_color(value: float, limit: float) -> tuple[int, int, int]:
    ratio = abs(value) / max(limit, 1e-6)
    if ratio >= 1.0:
        return _COLOR_ALERT
    if ratio >= 0.75:
        return _COLOR_WARN
    return _COLOR_OK


def draw_pose_hud(
    frame_bgr: np.ndarray,
    pose_frame: UpperBodyPoseFrame | None,
    metrics: BiomechanicalMetrics | None,
    thresholds: ThresholdConfig,
    fps: float,
    latency_ms: float,
    calibration_progress: float,
    is_calibrated: bool,
    is_recording: bool = False,
    mirror: bool = False,
    twin_overloads: dict[str, float] | None = None,
    show_record_hint: bool = True,
    extra_hint: str = "",
) -> np.ndarray:
    """Render upper-body skeleton and biomechanical telemetry panel onto a frame."""
    canvas = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
    h, w = canvas.shape[:2]

    if pose_frame is not None:
        pts_px = [
            (int(round((1.0 - x if mirror else x) * w)), int(round(y * h)))
            for x, y in pose_frame.image_xy
        ]
        for i, j in UPPER_BODY_EDGES:
            edge_vis = min(pose_frame.visibility[i], pose_frame.visibility[j])
            color = _COLOR_OK if edge_vis >= 0.5 else _COLOR_WARN
            cv2.line(canvas, pts_px[i], pts_px[j], color, 2, cv2.LINE_AA)

        for idx, (px, py) in enumerate(pts_px):
            dot_color = _COLOR_OK if pose_frame.visibility[idx] >= 0.5 else _COLOR_ALERT
            cv2.circle(canvas, (px, py), 5, dot_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 5, (20, 20, 20), 1, cv2.LINE_AA)

    # Semi-transparent telemetry panel
    panel_w = 420 if (metrics is not None and twin_overloads is not None) else 390
    if metrics is None:
        panel_h = 115
    elif twin_overloads is not None:
        panel_h = 291
    else:
        panel_h = 265
    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 38
    rec_tag = "  [REC]" if is_recording else ""
    cv2.putText(
        canvas,
        f"FPS: {fps:5.1f} | Pose: {latency_ms:4.1f} ms{rec_tag}",
        (24, y),
        font,
        0.55,
        _COLOR_ALERT if is_recording else _COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )
    y += 26

    if is_calibrated:
        cal_text = "Calibration: READY (Neutral Set)"
        cal_color = _COLOR_OK
    else:
        pct = int(round(calibration_progress * 100.0))
        cal_text = f"Calibrating Neutral Posture... {pct:3d}%"
        cal_color = _COLOR_WARN

    cv2.putText(canvas, cal_text, (24, y), font, 0.52, cal_color, 1, cv2.LINE_AA)
    y += 12

    if not is_calibrated:
        bar_w = panel_w - 24
        cv2.rectangle(canvas, (24, y), (24 + bar_w, y + 8), (60, 65, 75), -1)
        fill_w = int(round(bar_w * np.clip(calibration_progress, 0.0, 1.0)))
        if fill_w > 0:
            cv2.rectangle(canvas, (24, y), (24 + fill_w, y + 8), _COLOR_WARN, -1)
        y += 22
    else:
        y += 14

    if metrics is not None:
        rows: list[tuple[str, tuple[int, int, int]]] = [
            (
                f"Trunk Fwd Lean : {metrics.trunk_forward_lean_deg:+5.1f} deg",
                _metric_color(metrics.trunk_forward_lean_deg, thresholds.trunk_forward_lean_deg),
            ),
            (
                f"Trunk Lat Lean : {metrics.trunk_lateral_lean_deg:+5.1f} deg",
                _metric_color(metrics.trunk_lateral_lean_deg, thresholds.trunk_lateral_lean_deg),
            ),
            (
                f"Trunk Rotation : {metrics.trunk_rotation_deg:+5.1f} deg",
                _metric_color(metrics.trunk_rotation_deg, thresholds.trunk_rotation_deg),
            ),
            (
                f"L Shoulder Hike: {metrics.left_shoulder_elevation_cm:+5.1f} cm",
                _metric_color(metrics.left_shoulder_elevation_cm, thresholds.shoulder_elevation_cm),
            ),
            (
                f"R Shoulder Hike: {metrics.right_shoulder_elevation_cm:+5.1f} cm",
                _metric_color(metrics.right_shoulder_elevation_cm, thresholds.shoulder_elevation_cm),
            ),
            (
                f"Shoulder Elev  : L {metrics.left_shoulder_elevation_angle_deg:5.1f} | R {metrics.right_shoulder_elevation_angle_deg:5.1f} deg",
                _COLOR_TEXT,
            ),
            (
                f"Elbow Flexion  : L {metrics.left_elbow_flexion_deg:5.1f} | R {metrics.right_elbow_flexion_deg:5.1f} deg",
                _COLOR_TEXT,
            ),
        ]
        if twin_overloads is not None:
            lumb = twin_overloads.get("lumbar", 0.0)
            l_sh = twin_overloads.get("left_shoulder", 0.0)
            r_sh = twin_overloads.get("right_shoulder", 0.0)
            peak_load = max(twin_overloads.values()) if twin_overloads else 0.0
            rows.append(
                (
                    f"Twin Load (x)  : Lumb {lumb:4.2f} | L-Sh {l_sh:4.2f} | R-Sh {r_sh:4.2f}",
                    _metric_color(peak_load, 1.0),
                )
            )
        for label, color in rows:
            cv2.putText(canvas, label, (24, y), font, 0.50, color, 1, cv2.LINE_AA)
            y += 24
    else:
        cv2.putText(canvas, "No person detected in frame", (24, y + 8), font, 0.50, _COLOR_MUTED, 1, cv2.LINE_AA)

    # Bottom control bar
    bar_h = 30
    cv2.rectangle(canvas, (0, h - bar_h), (w, h), (18, 22, 28), -1)
    hint_text = (
        "[C] Recalibrate   [R] Toggle Record   [Q] Quit"
        if show_record_hint
        else "[C] Recalibrate   [Q] Quit"
    )
    if extra_hint:
        hint_text = f"{hint_text}   {extra_hint}"
    cv2.putText(
        canvas,
        hint_text,
        (16, h - 9),
        font,
        0.50,
        _COLOR_MUTED,
        1,
        cv2.LINE_AA,
    )
    return canvas
