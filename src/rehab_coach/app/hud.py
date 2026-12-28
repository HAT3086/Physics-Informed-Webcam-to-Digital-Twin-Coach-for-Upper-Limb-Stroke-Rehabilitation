"""Closed-loop clinical coaching HUD combining skeleton telemetry, AI bars, and cues."""

from __future__ import annotations

import cv2
import numpy as np

from rehab_coach.app.coaching import CoachingState
from rehab_coach.app.inference import PredictionResult
from rehab_coach.config import ThresholdConfig
from rehab_coach.vision.landmarks import BiomechanicalMetrics, UpperBodyPoseFrame
from rehab_coach.vision.visualizer import draw_pose_hud

_COLOR_OK = (80, 220, 120)     # green (BGR)
_COLOR_WARN = (0, 180, 255)    # amber (BGR)
_COLOR_ALERT = (60, 70, 245)   # red (BGR)
_COLOR_BG = (18, 22, 28)
_COLOR_BAR_BG = (55, 62, 72)
_COLOR_TEXT = (240, 245, 250)
_COLOR_MUTED = (170, 180, 190)

_SHORT_CLASS_NAMES: dict[str, str] = {
    "no_compensation": "No Comp",
    "shoulder_elevation": "Shld Hike",
    "trunk_rotation": "Trunk Rot",
    "lean_forward": "Lean Fwd",
}

_SHORT_REGION_NAMES: tuple[tuple[str, str], ...] = (
    ("lumbar", "Lumbar"),
    ("left_shoulder", "L-Shld"),
    ("right_shoulder", "R-Shld"),
    ("left_elbow", "L-Elb"),
    ("right_elbow", "R-Elb"),
)


def _severity_color(severity: str) -> tuple[int, int, int]:
    if severity == "alert":
        return _COLOR_ALERT
    if severity == "warn":
        return _COLOR_WARN
    return _COLOR_OK


def _overload_color(val: float) -> tuple[int, int, int]:
    if val >= 1.0:
        return _COLOR_ALERT
    if val >= 0.65:
        return _COLOR_WARN
    return _COLOR_OK


def _draw_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    bar_w: int,
    bar_h: int,
    frac: float,
    color: tuple[int, int, int],
) -> None:
    cv2.rectangle(canvas, (x, y), (x + bar_w, y + bar_h), _COLOR_BAR_BG, -1)
    fill_w = int(round(bar_w * float(np.clip(frac, 0.0, 1.0))))
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + bar_h), color, -1)


def draw_coach_hud(
    frame_bgr: np.ndarray,
    pose_frame: UpperBodyPoseFrame | None,
    metrics: BiomechanicalMetrics | None,
    thresholds: ThresholdConfig,
    coaching_state: CoachingState | None,
    prediction: PredictionResult | None,
    twin_overloads: dict[str, float] | None,
    fps: float,
    stage_ms: dict[str, float],
    calibration_progress: float,
    is_calibrated: bool,
    is_recording: bool = False,
    mirror: bool = False,
    show_record_hint: bool = True,
    active_arm: str = "both",
) -> np.ndarray:
    """Render full closed-loop coaching overlay onto a BGR frame."""
    canvas = draw_pose_hud(
        frame_bgr=frame_bgr,
        pose_frame=pose_frame,
        metrics=metrics,
        thresholds=thresholds,
        fps=fps,
        latency_ms=stage_ms.get("pose", 0.0),
        calibration_progress=calibration_progress,
        is_calibrated=is_calibrated,
        is_recording=is_recording,
        mirror=mirror,
        twin_overloads=None,
        show_record_hint=show_record_hint,
        extra_hint="[A] Arm",
    )
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Right-side AI Classifier & Joint-Load Panel
    if w >= 620:
        panel_w = min(330, max(210, w - 418))
        panel_h = 286
        x0 = w - panel_w - 12
        y0 = 12

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), _COLOR_BG, -1)
        cv2.addWeighted(overlay, 0.76, canvas, 0.24, 0.0, canvas)

        lx = x0 + 12
        label_w = 82 if panel_w >= 280 else 68
        bar_w = max(60, panel_w - label_w - 72)
        bx = lx + label_w
        y = y0 + 24

        buf_pct = int(round((prediction.buffer_fill_ratio if prediction else 0.0) * 100.0))
        cv2.putText(
            canvas,
            f"AI ({active_arm.upper()}) | buf {buf_pct}%",
            (lx, y),
            font,
            0.46,
            _COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )
        y += 16

        if coaching_state is not None and prediction is not None:
            for idx, cname in enumerate(prediction.class_names):
                prob = float(coaching_state.smoothed_probs[idx])
                short = _SHORT_CLASS_NAMES.get(cname, cname[:9])
                color = _COLOR_OK if idx == 0 else (_COLOR_ALERT if prob >= 0.45 else (_COLOR_WARN if prob >= 0.30 else _COLOR_MUTED))
                cv2.putText(canvas, short, (lx, y + 10), font, 0.42, _COLOR_TEXT, 1, cv2.LINE_AA)
                _draw_bar(canvas, bx, y, bar_w, 11, prob, color)
                cv2.putText(canvas, f"{prob * 100:3.0f}%", (bx + bar_w + 6, y + 10), font, 0.40, color, 1, cv2.LINE_AA)
                y += 22
        else:
            cv2.putText(canvas, "Waiting for pose...", (lx, y + 12), font, 0.42, _COLOR_MUTED, 1, cv2.LINE_AA)
            y += 88

        y += 8
        cv2.putText(canvas, "MuJoCo Joint Load (x ref)", (lx, y), font, 0.48, _COLOR_TEXT, 1, cv2.LINE_AA)
        y += 14

        for key, short in _SHORT_REGION_NAMES:
            is_inactive = (
                (active_arm == "right" and key in ("left_shoulder", "left_elbow"))
                or (active_arm == "left" and key in ("right_shoulder", "right_elbow"))
            )
            val = float(twin_overloads.get(key, 0.0)) if twin_overloads else 0.0
            color = _COLOR_MUTED if is_inactive else _overload_color(val)
            label_color = _COLOR_MUTED if is_inactive else _COLOR_TEXT
            cv2.putText(canvas, short, (lx, y + 10), font, 0.42, label_color, 1, cv2.LINE_AA)
            _draw_bar(canvas, bx, y, bar_w, 11, 0.0 if is_inactive else val / 1.5, color)
            cv2.putText(canvas, f"{val:4.2f}", (bx + bar_w + 6, y + 10), font, 0.40, color, 1, cv2.LINE_AA)
            y += 21

        y += 8
        good_pct = (coaching_state.good_form_ratio * 100.0) if coaching_state else 100.0
        foot_text = (
            f"Twin {stage_ms.get('twin', 0.0):.1f}ms | "
            f"AI {stage_ms.get('infer', 0.0):.1f}ms | "
            f"Good {good_pct:.0f}%"
        )
        cv2.putText(canvas, foot_text, (lx, min(y + 4, y0 + panel_h - 10)), font, 0.40, _COLOR_MUTED, 1, cv2.LINE_AA)

    # Bottom Coaching Cue Banner (just above 30px hotkey bar)
    cue_text = (
        coaching_state.cue_text
        if coaching_state is not None
        else ("Hold neutral seated posture to calibrate..." if not is_calibrated else "Waiting for person in frame...")
    )
    sev = coaching_state.severity if (coaching_state is not None and is_calibrated) else "warn"
    sev_color = _severity_color(sev) if (coaching_state is not None or not is_calibrated) else _COLOR_MUTED

    banner_h = 40
    by1 = h - 30 - 6
    by0 = by1 - banner_h
    bx0, bx1 = 12, w - 12

    overlay_b = canvas.copy()
    cv2.rectangle(overlay_b, (bx0, by0), (bx1, by1), _COLOR_BG, -1)
    cv2.addWeighted(overlay_b, 0.84, canvas, 0.16, 0.0, canvas)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), sev_color, 2)
    cv2.putText(canvas, cue_text, (bx0 + 16, by0 + 26), font, 0.62, sev_color, 2, cv2.LINE_AA)

    return canvas
