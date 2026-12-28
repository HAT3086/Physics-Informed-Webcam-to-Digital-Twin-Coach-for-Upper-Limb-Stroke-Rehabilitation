"""Anti-flicker hysteresis coaching state machine and clinical cue generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rehab_coach.app.inference import PredictionResult
from rehab_coach.config import ThresholdConfig
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.twin.dynamics import InverseDynamicsResult
from rehab_coach.vision.landmarks import VALID_ACTIVE_ARMS, BiomechanicalMetrics

_ACTIVE_LOAD_REGIONS: dict[str, tuple[str, ...]] = {
    "both": ("lumbar", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow"),
    "left": ("lumbar", "left_shoulder", "left_elbow"),
    "right": ("lumbar", "right_shoulder", "right_elbow"),
}


@dataclass(slots=True)
class CoachingState:
    """Instantaneous smoothed prediction, alert state, cue text, and session metrics."""

    smoothed_probs: np.ndarray
    active_alert: str
    severity: str  # "ok", "warn", or "alert"
    cue_text: str
    good_form_ratio: float
    alert_counts: dict[str, int]


class CoachingEngine:
    """Debounces temporal predictions with hysteresis and emits actionable clinical cues."""

    def __init__(
        self,
        class_names: tuple[str, ...] = TRSPD_CLASS_NAMES,
        prob_ema_alpha: float = 0.25,
        alert_prob_threshold: float = 0.45,
        clear_prob_threshold: float = 0.30,
        min_alert_frames: int = 6,
        overload_warn_threshold: float = 0.90,
        active_arm: str = "both",
        low_conf_clear_frames: int = 3,
        thresholds: ThresholdConfig | None = None,
        kinematic_gate_ratio: float = 0.50,
    ) -> None:
        if clear_prob_threshold > alert_prob_threshold:
            raise ValueError("clear_prob_threshold must be <= alert_prob_threshold.")
        if kinematic_gate_ratio < 0.0:
            raise ValueError("kinematic_gate_ratio must be >= 0.0.")
        arm = str(active_arm).lower()
        if arm not in VALID_ACTIVE_ARMS:
            raise ValueError(
                f"Unsupported active_arm '{active_arm}'; expected one of {VALID_ACTIVE_ARMS}."
            )
        self.class_names = tuple(class_names)
        self.prob_ema_alpha = float(np.clip(prob_ema_alpha, 0.01, 1.0))
        self.alert_prob_threshold = float(alert_prob_threshold)
        self.clear_prob_threshold = float(clear_prob_threshold)
        self.min_alert_frames = max(1, int(min_alert_frames))
        self.overload_warn_threshold = float(overload_warn_threshold)
        self.active_arm = arm
        self.low_conf_clear_frames = max(1, int(low_conf_clear_frames))
        self.thresholds = thresholds
        self.kinematic_gate_ratio = float(kinematic_gate_ratio)

        self._name_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self._smoothed = np.zeros(len(self.class_names), dtype=np.float32)
        self._smoothed[0] = 1.0
        self._has_obs = False

        self._active_alert: str = "none"
        self._candidate_name: str = "none"
        self._candidate_streak: int = 0

        self._calibrated_frames: int = 0
        self._good_frames: int = 0
        self._paused_frames: int = 0
        self._low_conf_streak: int = 0
        self._vetoed_ood_frames: int = 0
        self._alert_counts: dict[str, int] = {
            name: 0 for name in self.class_names[1:]
        }
        self._alert_counts["joint_load"] = 0
        self._last_load_warn_active = False

    def set_active_arm(self, active_arm: str) -> None:
        """Switch active rehabilitation arm (``'both'``, ``'left'``, or ``'right'``)."""
        arm = str(active_arm).lower()
        if arm not in VALID_ACTIVE_ARMS:
            raise ValueError(
                f"Unsupported active_arm '{active_arm}'; expected one of {VALID_ACTIVE_ARMS}."
            )
        self.active_arm = arm
        self._last_load_warn_active = False

    def reset(self) -> None:
        """Reset smoothing, hysteresis streaks, and session counters."""
        self._smoothed.fill(0.0)
        self._smoothed[0] = 1.0
        self._has_obs = False
        self._active_alert = "none"
        self._candidate_name = "none"
        self._candidate_streak = 0
        self._calibrated_frames = 0
        self._good_frames = 0
        self._paused_frames = 0
        self._low_conf_streak = 0
        self._vetoed_ood_frames = 0
        for key in self._alert_counts:
            self._alert_counts[key] = 0
        self._last_load_warn_active = False

    def _passes_kinematic_gate(
        self,
        comp_name: str,
        metrics: BiomechanicalMetrics | None,
    ) -> bool:
        """Cross-check AI softmax alert against calibrated 3D kinematics to veto OOD errors."""
        if metrics is None or self.thresholds is None or self.kinematic_gate_ratio <= 0.0:
            return True
        ratio = self.kinematic_gate_ratio
        if comp_name == "lean_forward":
            return bool(metrics.trunk_forward_lean_deg >= ratio * self.thresholds.trunk_forward_lean_deg)
        if comp_name == "trunk_rotation":
            return bool(abs(metrics.trunk_rotation_deg) >= ratio * self.thresholds.trunk_rotation_deg)
        if comp_name == "shoulder_elevation":
            if self.active_arm == "left":
                hike = metrics.left_shoulder_elevation_cm
            elif self.active_arm == "right":
                hike = metrics.right_shoulder_elevation_cm
            else:
                hike = max(metrics.left_shoulder_elevation_cm, metrics.right_shoulder_elevation_cm)
            return bool(hike >= ratio * self.thresholds.shoulder_elevation_cm)
        return True

    def _build_compensation_cue(
        self,
        alert_name: str,
        metrics: BiomechanicalMetrics | None,
    ) -> str:
        if alert_name == "lean_forward":
            return "Sit upright - avoid leaning forward"
        if alert_name == "trunk_rotation":
            return "Keep chest facing forward - avoid twisting torso"
        if alert_name == "shoulder_elevation":
            if metrics is not None:
                if self.active_arm == "left" and metrics.left_shoulder_elevation_cm >= 1.5:
                    return "Relax your left shoulder down (avoid shrugging)"
                if self.active_arm == "right" and metrics.right_shoulder_elevation_cm >= 1.5:
                    return "Relax your right shoulder down (avoid shrugging)"
                diff = metrics.left_shoulder_elevation_cm - metrics.right_shoulder_elevation_cm
                if diff > 0.5:
                    return "Relax your left shoulder down (avoid shrugging)"
                if diff < -0.5:
                    return "Relax your right shoulder down (avoid shrugging)"
            if self.active_arm in ("left", "right"):
                return f"Relax your {self.active_arm} shoulder down (avoid shrugging)"
            return "Relax both shoulders down (avoid shrugging)"
        return f"Adjust posture - reduce {alert_name.replace('_', ' ')}"

    def update(
        self,
        prediction: PredictionResult,
        metrics: BiomechanicalMetrics | None = None,
        id_res: InverseDynamicsResult | None = None,
        is_calibrated: bool = True,
        tracking_confident: bool = True,
    ) -> CoachingState:
        """Ingest one frame's prediction and physics state and return current coaching cues."""
        if not is_calibrated:
            raw = np.asarray(prediction.raw_probs, dtype=np.float32)
            if not self._has_obs:
                self._smoothed = raw.copy()
                self._has_obs = True
            else:
                a = self.prob_ema_alpha
                self._smoothed = (1.0 - a) * self._smoothed + a * raw
            ratio = (
                float(self._good_frames / self._calibrated_frames)
                if self._calibrated_frames > 0
                else 1.0
            )
            return CoachingState(
                smoothed_probs=self._smoothed.copy(),
                active_alert="none",
                severity="ok",
                cue_text="Hold neutral seated posture to calibrate...",
                good_form_ratio=ratio,
                alert_counts=dict(self._alert_counts),
            )

        if not tracking_confident:
            self._paused_frames += 1
            self._low_conf_streak += 1
            self._candidate_name = "none"
            self._candidate_streak = 0
            self._last_load_warn_active = False
            if self._low_conf_streak >= self.low_conf_clear_frames:
                self._active_alert = "none"
            ratio = (
                float(self._good_frames / self._calibrated_frames)
                if self._calibrated_frames > 0
                else 1.0
            )
            return CoachingState(
                smoothed_probs=self._smoothed.copy(),
                active_alert="paused",
                severity="warn",
                cue_text="Tracking paused - keep shoulders & active arm in view",
                good_form_ratio=ratio,
                alert_counts=dict(self._alert_counts),
            )

        self._low_conf_streak = 0
        raw = np.asarray(prediction.raw_probs, dtype=np.float32)
        if not self._has_obs:
            self._smoothed = raw.copy()
            self._has_obs = True
        else:
            a = self.prob_ema_alpha
            self._smoothed = (1.0 - a) * self._smoothed + a * raw

        self._calibrated_frames += 1

        # Hysteresis state machine over compensatory classes (indices 1..C-1)
        if self._active_alert in ("none", "joint_load"):
            comp_order = sorted(
                range(1, len(self.class_names)),
                key=lambda idx: float(self._smoothed[idx]),
                reverse=True,
            )
            any_above = False
            chosen_name: str | None = None
            for idx in comp_order:
                prob = float(self._smoothed[idx])
                if prob < self.alert_prob_threshold:
                    break
                any_above = True
                cname = self.class_names[idx]
                if self._passes_kinematic_gate(cname, metrics):
                    chosen_name = cname
                    break

            if chosen_name is not None:
                if self._candidate_name == chosen_name:
                    self._candidate_streak += 1
                else:
                    self._candidate_name = chosen_name
                    self._candidate_streak = 1

                if self._candidate_streak >= self.min_alert_frames:
                    self._active_alert = chosen_name
                    self._alert_counts[chosen_name] = self._alert_counts.get(chosen_name, 0) + 1
                    self._candidate_streak = 0
                    self._last_load_warn_active = False
            else:
                if any_above:
                    self._vetoed_ood_frames += 1
                self._candidate_name = "none"
                self._candidate_streak = 0
        else:
            active_idx = self._name_to_idx.get(self._active_alert, 0)
            if (
                float(self._smoothed[active_idx]) < self.clear_prob_threshold
                or not self._passes_kinematic_gate(self._active_alert, metrics)
            ):
                self._active_alert = "none"
                self._candidate_name = "none"
                self._candidate_streak = 0

        peak_region = "lumbar"
        peak_active_load = 0.0
        if id_res is not None:
            allowed = _ACTIVE_LOAD_REGIONS[self.active_arm]
            active_items = [
                (k, float(v)) for k, v in id_res.overload_by_region.items() if k in allowed
            ]
            if active_items:
                peak_region, peak_active_load = max(active_items, key=lambda kv: kv[1])

        if self._active_alert not in ("none", "joint_load"):
            display_alert = self._active_alert
            severity = "alert"
            cue_text = self._build_compensation_cue(display_alert, metrics)
        elif id_res is not None and peak_active_load >= self.overload_warn_threshold:
            display_alert = "joint_load"
            severity = "warn"
            cue_text = f"Form OK - watch peak {peak_region.replace('_', ' ')} load"
            if not self._last_load_warn_active:
                self._alert_counts["joint_load"] += 1
                self._last_load_warn_active = True
        else:
            display_alert = "none"
            severity = "ok"
            cue_text = "Good form - maintain steady control"
            self._good_frames += 1
            self._last_load_warn_active = False

        good_ratio = float(self._good_frames / max(self._calibrated_frames, 1))
        return CoachingState(
            smoothed_probs=self._smoothed.copy(),
            active_alert=display_alert,
            severity=severity,
            cue_text=cue_text,
            good_form_ratio=good_ratio,
            alert_counts=dict(self._alert_counts),
        )

    def session_summary(self) -> dict[str, Any]:
        """Return session-level coaching statistics for reporting and profiling."""
        return {
            "active_arm": self.active_arm,
            "calibrated_frames": self._calibrated_frames,
            "good_frames": self._good_frames,
            "paused_frames": self._paused_frames,
            "vetoed_ood_frames": self._vetoed_ood_frames,
            "good_form_ratio": (
                float(self._good_frames / self._calibrated_frames)
                if self._calibrated_frames > 0
                else 0.0
            ),
            "alert_counts": dict(self._alert_counts),
        }
