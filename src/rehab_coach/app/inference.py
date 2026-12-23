"""Live causal sliding-window classifier wrapper for Week-4 PyTorch checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rehab_coach.data.trspd import DEFAULT_ARM_SUM_M, TRSPD_CLASS_NAMES
from rehab_coach.models.dataset import FEATURE_SETS, FeatureStandardizer
from rehab_coach.models.trainer import load_checkpoint
from rehab_coach.twin.dynamics import InverseDynamicsResult
from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
)


def normalize_arm_sum(
    world_xyz: np.ndarray,
    target_arm_sum_m: float = DEFAULT_ARM_SUM_M,
) -> np.ndarray:
    """Scale a ``(9, 3)`` pelvis-centered pose to match TRSPD's rigid 4-segment arm sum."""
    pts = np.asarray(world_xyz, dtype=np.float64)
    if pts.shape != (9, 3):
        raise ValueError(f"Expected world_xyz shape (9, 3), got {pts.shape}.")

    l_uarm = float(np.linalg.norm(pts[IDX_LEFT_ELBOW] - pts[IDX_LEFT_SHOULDER]))
    r_uarm = float(np.linalg.norm(pts[IDX_RIGHT_ELBOW] - pts[IDX_RIGHT_SHOULDER]))
    l_farm = float(np.linalg.norm(pts[IDX_LEFT_WRIST] - pts[IDX_LEFT_ELBOW]))
    r_farm = float(np.linalg.norm(pts[IDX_RIGHT_WRIST] - pts[IDX_RIGHT_ELBOW]))
    arm_sum = max(l_uarm + r_uarm + l_farm + r_farm, 1e-4)
    return pts * (float(target_arm_sum_m) / arm_sum)


def resolve_device(device_spec: str | torch.device) -> torch.device:
    """Resolve ``'auto'`` / ``'cuda'`` / ``'cpu'`` into a concrete ``torch.device``."""
    if isinstance(device_spec, torch.device):
        return device_spec
    spec = str(device_spec).lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


@dataclass(slots=True)
class PredictionResult:
    """Single-step output from ``SlidingWindowClassifier``."""

    class_names: tuple[str, ...]
    raw_probs: np.ndarray  # (C,) float32
    predicted_idx: int
    predicted_label: str
    confidence: float
    buffer_fill_ratio: float


class SlidingWindowClassifier:
    """Rolling causal ring-buffer wrapper matching ``CausalWindowDataset`` edge-padding."""

    def __init__(
        self,
        model: nn.Module,
        standardizer: FeatureStandardizer,
        feature_set: str,
        window_size: int,
        class_names: tuple[str, ...] = TRSPD_CLASS_NAMES,
        device: str | torch.device = "cpu",
        target_arm_sum_m: float = DEFAULT_ARM_SUM_M,
    ) -> None:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_set '{feature_set}'; expected one of {FEATURE_SETS}.")
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")

        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.standardizer = standardizer
        self.feature_set = feature_set
        self.window_size = int(window_size)
        self.class_names = tuple(class_names)
        self.target_arm_sum_m = float(target_arm_sum_m)
        self.in_dim = int(standardizer.mean.shape[0])

        self._buffer = np.zeros((self.window_size, self.in_dim), dtype=np.float32)
        self._initialized = False
        self._real_frames = 0

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        target_arm_sum_m: float = DEFAULT_ARM_SUM_M,
    ) -> SlidingWindowClassifier:
        """Load a Week-4 checkpoint into a live sliding-window classifier."""
        resolved_device = resolve_device(device)
        model, standardizer, meta = load_checkpoint(checkpoint_path, device=resolved_device)
        return cls(
            model=model,
            standardizer=standardizer,
            feature_set=str(meta["feature_set"]),
            window_size=int(meta["window_size"]),
            class_names=tuple(meta["class_names"]),
            device=resolved_device,
            target_arm_sum_m=target_arm_sum_m,
        )

    def reset(self) -> None:
        """Clear ring buffer so the next frame edge-pads fresh."""
        self._buffer.fill(0.0)
        self._initialized = False
        self._real_frames = 0

    def _extract_vector(
        self,
        aligned_world_xyz: np.ndarray,
        id_res: InverseDynamicsResult | None,
    ) -> np.ndarray:
        if self.feature_set == "raw_xyz":
            scaled = normalize_arm_sum(aligned_world_xyz, self.target_arm_sum_m)
            return scaled.reshape(-1).astype(np.float32)
        if id_res is None:
            raise ValueError(
                f"Feature set '{self.feature_set}' requires InverseDynamicsResult from the MuJoCo twin."
            )
        if self.feature_set == "ik_kinematics":
            return np.concatenate([id_res.qpos, id_res.qvel], axis=-1).astype(np.float32)
        return np.concatenate(
            [id_res.qpos, id_res.qvel, id_res.qfrc_inverse], axis=-1
        ).astype(np.float32)

    @torch.inference_mode()
    def update(
        self,
        aligned_world_xyz: np.ndarray,
        id_res: InverseDynamicsResult | None = None,
    ) -> PredictionResult:
        """Push one frame into the causal ring buffer and return class probabilities."""
        raw_vec = self._extract_vector(aligned_world_xyz, id_res)
        std_vec = self.standardizer.transform(raw_vec)

        if not self._initialized:
            self._buffer[:] = std_vec[None, :]
            self._initialized = True
        else:
            if self.window_size > 1:
                self._buffer[:-1] = self._buffer[1:]
            self._buffer[-1] = std_vec

        self._real_frames += 1
        x_tensor = torch.from_numpy(self._buffer).unsqueeze(0).to(self.device)
        logits = self.model(x_tensor)
        probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy().astype(np.float32)

        pred_idx = int(np.argmax(probs))
        return PredictionResult(
            class_names=self.class_names,
            raw_probs=probs,
            predicted_idx=pred_idx,
            predicted_label=self.class_names[pred_idx],
            confidence=float(probs[pred_idx]),
            buffer_fill_ratio=float(min(1.0, self._real_frames / self.window_size)),
        )
