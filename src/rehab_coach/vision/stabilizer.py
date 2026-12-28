"""Temporal anti-swap and outlier-jump stabilizer for upper-body pose landmarks."""

from __future__ import annotations

import numpy as np

from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_WRIST,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_WRIST,
)

_GUARDED_JOINTS: tuple[int, ...] = (
    IDX_LEFT_ELBOW,
    IDX_RIGHT_ELBOW,
    IDX_LEFT_WRIST,
    IDX_RIGHT_WRIST,
)


class PoseLandmarkStabilizer:
    """Corrects transient L/R wrist swaps and damps impossible single-frame jumps."""

    def __init__(
        self,
        max_gap_sec: float = 0.35,
        swap_min_jump_m: float = 0.22,
        swap_improvement_ratio: float = 0.50,
        max_forearm_m: float = 0.48,
        min_jump_m: float = 0.14,
        max_speed_m_s: float = 3.8,
        outlier_blend: float = 0.35,
        outlier_vis_scale: float = 0.35,
        max_outlier_streak: int = 4,
        min_track_vis: float = 0.45,
    ) -> None:
        self.max_gap_sec = float(max_gap_sec)
        self.swap_min_jump_m = float(swap_min_jump_m)
        self.swap_improvement_ratio = float(swap_improvement_ratio)
        self.max_forearm_m = float(max_forearm_m)
        self.min_jump_m = float(min_jump_m)
        self.max_speed_m_s = float(max_speed_m_s)
        self.outlier_blend = float(np.clip(outlier_blend, 0.0, 1.0))
        self.outlier_vis_scale = float(np.clip(outlier_vis_scale, 0.0, 1.0))
        self.max_outlier_streak = max(1, int(max_outlier_streak))
        self.min_track_vis = float(min_track_vis)

        self._prev_world: np.ndarray | None = None
        self._prev_image: np.ndarray | None = None
        self._prev_vis: np.ndarray | None = None
        self._prev_ts: float | None = None
        self._outlier_streak: list[int] = [0] * 9
        self.swaps_corrected: int = 0
        self.outliers_damped: int = 0

    def reset(self) -> None:
        """Clear temporal tracking history, streaks, and diagnostic counters."""
        self._prev_world = None
        self._prev_image = None
        self._prev_vis = None
        self._prev_ts = None
        self._outlier_streak = [0] * 9
        self.swaps_corrected = 0
        self.outliers_damped = 0

    def update(
        self,
        world_xyz: np.ndarray,
        image_xy: np.ndarray,
        visibility: np.ndarray,
        timestamp_sec: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stabilize one frame's canonical 3D pose, 2D image coords, and visibility."""
        w = np.asarray(world_xyz, dtype=np.float64).copy()
        img = np.asarray(image_xy, dtype=np.float64).copy()
        vis = np.asarray(visibility, dtype=np.float64).copy()
        ts = float(timestamp_sec)

        # Sanitize any non-finite sensor coordinates before history/swap math
        for j in range(9):
            if not np.all(np.isfinite(w[j])) or not np.all(np.isfinite(img[j])):
                if self._prev_world is not None and self._prev_image is not None:
                    w[j] = self._prev_world[j]
                    img[j] = self._prev_image[j]
                else:
                    w[j] = 0.0
                    img[j] = 0.0
                vis[j] = 0.0
                self.outliers_damped += 1
        vis = np.where(np.isfinite(vis), np.clip(vis, 0.0, 1.0), 0.0)

        if self._prev_world is None or self._prev_image is None or self._prev_vis is None or self._prev_ts is None:
            self._outlier_streak = [0] * 9
            self._prev_world = w.copy()
            self._prev_image = img.copy()
            self._prev_vis = vis.copy()
            self._prev_ts = ts
            return w, img, vis

        dt = ts - self._prev_ts
        if dt <= 0.0 or dt > self.max_gap_sec:
            self._outlier_streak = [0] * 9
            self._prev_world = w.copy()
            self._prev_image = img.copy()
            self._prev_vis = vis.copy()
            self._prev_ts = ts
            return w, img, vis

        prev_w = self._prev_world
        prev_img = self._prev_image
        prev_vis = self._prev_vis

        # 1. Anti-swap guard for left/right wrist swaps during cross-body overlap
        if (
            prev_vis[IDX_LEFT_WRIST] >= self.min_track_vis
            and prev_vis[IDX_RIGHT_WRIST] >= self.min_track_vis
            and vis[IDX_LEFT_WRIST] >= 0.35
            and vis[IDX_RIGHT_WRIST] >= 0.35
        ):
            d_keep = float(
                np.linalg.norm(w[IDX_LEFT_WRIST] - prev_w[IDX_LEFT_WRIST])
                + np.linalg.norm(w[IDX_RIGHT_WRIST] - prev_w[IDX_RIGHT_WRIST])
            )
            d_swap = float(
                np.linalg.norm(w[IDX_LEFT_WRIST] - prev_w[IDX_RIGHT_WRIST])
                + np.linalg.norm(w[IDX_RIGHT_WRIST] - prev_w[IDX_LEFT_WRIST])
            )
            fl_swap = float(np.linalg.norm(w[IDX_RIGHT_WRIST] - w[IDX_LEFT_ELBOW]))
            fr_swap = float(np.linalg.norm(w[IDX_LEFT_WRIST] - w[IDX_RIGHT_ELBOW]))
            fl_keep = float(np.linalg.norm(w[IDX_LEFT_WRIST] - w[IDX_LEFT_ELBOW]))
            fr_keep = float(np.linalg.norm(w[IDX_RIGHT_WRIST] - w[IDX_RIGHT_ELBOW]))
            forearm_ok = (fl_swap <= self.max_forearm_m and fr_swap <= self.max_forearm_m) or (
                max(fl_swap, fr_swap) < max(fl_keep, fr_keep)
            )
            if (
                d_keep > self.swap_min_jump_m
                and d_swap < self.swap_improvement_ratio * d_keep
                and forearm_ok
            ):
                w[[IDX_LEFT_WRIST, IDX_RIGHT_WRIST]] = w[[IDX_RIGHT_WRIST, IDX_LEFT_WRIST]]
                img[[IDX_LEFT_WRIST, IDX_RIGHT_WRIST]] = img[[IDX_RIGHT_WRIST, IDX_LEFT_WRIST]]
                vis[[IDX_LEFT_WRIST, IDX_RIGHT_WRIST]] = vis[[IDX_RIGHT_WRIST, IDX_LEFT_WRIST]]
                self.swaps_corrected += 1

        # 2. Single-joint outlier jump guard with streak recovery
        max_jump = max(self.min_jump_m, self.max_speed_m_s * dt)
        damped_joints: set[int] = set()
        for j in _GUARDED_JOINTS:
            if prev_vis[j] >= self.min_track_vis and vis[j] >= self.min_track_vis:
                delta = w[j] - prev_w[j]
                jump = float(np.linalg.norm(delta))
                if jump > max_jump:
                    self._outlier_streak[j] += 1
                    if self._outlier_streak[j] < self.max_outlier_streak:
                        w[j] = prev_w[j] + delta * ((self.outlier_blend * max_jump) / jump)
                        img[j] = prev_img[j] + self.outlier_blend * (img[j] - prev_img[j])
                        vis[j] *= self.outlier_vis_scale
                        self.outliers_damped += 1
                        damped_joints.add(j)
                    else:
                        self._outlier_streak[j] = 0
                else:
                    self._outlier_streak[j] = 0
            else:
                self._outlier_streak[j] = 0

        # Update stored history only for confident non-damped joints so outlier streaks
        # stay anchored to the last trustworthy pose until max_outlier_streak is reached.
        for j in range(9):
            if j in damped_joints:
                continue
            if vis[j] >= self.min_track_vis:
                prev_w[j] = w[j]
                prev_img[j] = img[j]
            prev_vis[j] = vis[j]
        self._prev_ts = ts
        return w, img, vis
