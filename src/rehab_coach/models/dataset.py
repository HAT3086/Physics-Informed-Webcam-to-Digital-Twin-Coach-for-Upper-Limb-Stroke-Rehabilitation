"""Feature-set extraction, zero-leakage standardization, and causal sliding-window dataset."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from rehab_coach.data.features import TrialFeatureBundle

FEATURE_SETS: tuple[str, ...] = ("raw_xyz", "ik_kinematics", "physics_informed")


def feature_dim(feature_set: str) -> int:
    """Return input channel dimension for a named ablation feature set."""
    if feature_set == "raw_xyz":
        return 27  # 9 joints * 3 coords
    if feature_set == "ik_kinematics":
        return 26  # 13 qpos + 13 qvel
    if feature_set == "physics_informed":
        return 39  # 13 qpos + 13 qvel + 13 qfrc_inverse
    raise ValueError(f"Unknown feature_set '{feature_set}'; expected one of {FEATURE_SETS}.")


def extract_feature_matrix(bundle: TrialFeatureBundle, feature_set: str) -> np.ndarray:
    """Extract a ``(T, D)`` float32 feature matrix from one ``TrialFeatureBundle``."""
    n_frames = bundle.labels.shape[0]
    if feature_set == "raw_xyz":
        mat = bundle.world_xyz.reshape(n_frames, -1)
    elif feature_set == "ik_kinematics":
        mat = np.concatenate([bundle.qpos, bundle.qvel], axis=-1)
    elif feature_set == "physics_informed":
        mat = np.concatenate([bundle.qpos, bundle.qvel, bundle.qfrc_inverse], axis=-1)
    else:
        raise ValueError(f"Unknown feature_set '{feature_set}'; expected one of {FEATURE_SETS}.")
    return np.asarray(mat, dtype=np.float32)


@dataclass(slots=True)
class FeatureStandardizer:
    """Channel-wise z-score scaler fitted strictly on training-fold trials."""

    mean: np.ndarray  # (D,) float32
    std: np.ndarray   # (D,) float32

    @classmethod
    def fit(cls, bundles: list[TrialFeatureBundle], feature_set: str) -> FeatureStandardizer:
        if not bundles:
            raise ValueError("Cannot fit FeatureStandardizer on an empty bundle list.")
        mats = [extract_feature_matrix(b, feature_set).astype(np.float64) for b in bundles]
        all_rows = np.concatenate(mats, axis=0)
        mean = np.mean(all_rows, axis=0)
        std = np.std(all_rows, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        return (arr - self.mean) / self.std


class TensorWindowBatcher:
    """Device-resident vectorized batcher for zero-copy causal window slicing."""

    def __init__(
        self,
        flat_padded: np.ndarray,
        flat_starts: np.ndarray,
        labels: np.ndarray,
        window_size: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.window_size = int(window_size)
        self._flat = torch.from_numpy(flat_padded).to(device)
        self._starts = torch.from_numpy(flat_starts).to(device)
        self._labels = torch.from_numpy(labels).to(device)
        self._offsets = torch.arange(self.window_size, dtype=torch.long, device=device)

    def __len__(self) -> int:
        return int(self._labels.size(0))

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = False,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n_items = len(self)
        if n_items == 0:
            return
        indices = (
            torch.randperm(n_items, device=self.device)
            if shuffle
            else torch.arange(n_items, device=self.device)
        )
        for pos in range(0, n_items, batch_size):
            batch_idx = indices[pos : pos + batch_size]
            frame_idx = self._starts[batch_idx].unsqueeze(1) + self._offsets.unsqueeze(0)
            yield self._flat[frame_idx], self._labels[batch_idx]


class CausalWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Causal sliding-window dataset ``[t - W + 1 .. t] -> labels[t]`` with zero trial bleed.

    Leading frames before ``t = W - 1`` are edge-padded by repeating frame 0,
    matching ring-buffer initialization during live webcam streaming.
    """

    def __init__(
        self,
        bundles: list[TrialFeatureBundle],
        feature_set: str,
        standardizer: FeatureStandardizer,
        window_size: int = 45,
        stride: int = 1,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if stride < 1:
            raise ValueError("stride must be >= 1.")

        self.feature_set = feature_set
        self.window_size = int(window_size)
        self.stride = int(stride)

        pad = self.window_size - 1
        self._padded_trials: list[np.ndarray] = []
        self._index: list[tuple[int, int]] = []
        flat_starts_list: list[int] = []
        labels_list: list[int] = []
        self.subject_ids: list[str] = []
        self.cohorts: list[str] = []
        running_offset = 0

        for t_idx, bundle in enumerate(bundles):
            feats = standardizer.transform(extract_feature_matrix(bundle, feature_set))
            if pad > 0:
                padded = np.pad(feats, ((pad, 0), (0, 0)), mode="edge")
            else:
                padded = feats
            padded_c = np.ascontiguousarray(padded, dtype=np.float32)
            self._padded_trials.append(padded_c)

            n_frames = int(bundle.labels.shape[0])
            for frame_idx in range(0, n_frames, self.stride):
                self._index.append((t_idx, frame_idx))
                flat_starts_list.append(running_offset + frame_idx)
                labels_list.append(int(bundle.labels[frame_idx]))
                self.subject_ids.append(bundle.subject_id)
                self.cohorts.append(bundle.cohort)
            running_offset += int(padded_c.shape[0])

        dim = feature_dim(feature_set)
        self._flat_padded = (
            np.ascontiguousarray(np.concatenate(self._padded_trials, axis=0), dtype=np.float32)
            if self._padded_trials
            else np.zeros((0, dim), dtype=np.float32)
        )
        self._flat_starts = np.asarray(flat_starts_list, dtype=np.int64)
        self.labels_array = np.asarray(labels_list, dtype=np.int64)

    def to_batcher(self, device: torch.device) -> TensorWindowBatcher:
        """Create a device-resident vectorized batcher (uploads dataset once)."""
        return TensorWindowBatcher(
            flat_padded=self._flat_padded,
            flat_starts=self._flat_starts,
            labels=self.labels_array,
            window_size=self.window_size,
            device=device,
        )

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        trial_idx, frame_idx = self._index[idx]
        window = self._padded_trials[trial_idx][frame_idx : frame_idx + self.window_size]
        x = torch.from_numpy(window)
        y = torch.tensor(self.labels_array[idx], dtype=torch.long)
        return x, y


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int = 4,
    power: float = 0.5,
) -> torch.Tensor:
    """Compute smoothed inverse-frequency class weights normalized to mean 1.0."""
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes)[:num_classes].astype(np.float64)
    total = float(max(arr.size, 1))
    raw = (total / (num_classes * np.maximum(counts, 1.0))) ** float(power)
    normalized = raw / max(float(np.mean(raw)), 1e-8)
    return torch.tensor(normalized, dtype=torch.float32)
