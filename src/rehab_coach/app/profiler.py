"""Per-stage real-time latency profiler and FPS tracker."""

from __future__ import annotations

import time
from typing import Any

import numpy as np


class StageProfiler:
    """Collects per-frame millisecond timings across named pipeline stages."""

    def __init__(self, stages: tuple[str, ...] = ("capture", "pose", "twin", "infer", "render", "total")) -> None:
        self._stages = stages
        self._samples: dict[str, list[float]] = {name: [] for name in stages}
        self._last_ms: dict[str, float] = {name: 0.0 for name in stages}
        self._t_start = time.perf_counter()
        self._prev_tick: float | None = None
        self._fps_ema: float = 0.0
        self._total_frames: int = 0

    @property
    def fps_ema(self) -> float:
        return self._fps_ema

    @property
    def last_ms(self) -> dict[str, float]:
        return dict(self._last_ms)

    def tick_frame(self) -> float:
        """Record one completed loop frame and return updated EMA FPS."""
        now = time.perf_counter()
        if self._prev_tick is not None:
            dt = max(now - self._prev_tick, 1e-6)
            inst_fps = 1.0 / dt
            self._fps_ema = inst_fps if self._total_frames <= 1 else (0.9 * self._fps_ema + 0.1 * inst_fps)
        self._prev_tick = now
        self._total_frames += 1
        return self._fps_ema

    def record(self, stage: str, ms: float) -> None:
        """Append one millisecond duration measurement for ``stage``."""
        val = float(ms)
        self._samples.setdefault(stage, []).append(val)
        self._last_ms[stage] = val

    def summary(self) -> dict[str, Any]:
        """Compute mean and p95 latency (ms) per stage plus overall throughput."""
        elapsed_s = max(time.perf_counter() - self._t_start, 1e-6)
        stage_stats: dict[str, dict[str, float]] = {}
        for stage, vals in self._samples.items():
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                stage_stats[stage] = {
                    "count": int(arr.size),
                    "mean_ms": float(np.mean(arr)),
                    "p95_ms": float(np.percentile(arr, 95)),
                    "max_ms": float(np.max(arr)),
                }
        return {
            "total_frames": self._total_frames,
            "elapsed_s": elapsed_s,
            "mean_fps": float(self._total_frames / elapsed_s),
            "stages": stage_stats,
        }

    def format_report(self) -> str:
        """Format a compact human-readable latency summary table."""
        stats = self.summary()
        lines = [
            f"Frames: {stats['total_frames']} in {stats['elapsed_s']:.2f}s ({stats['mean_fps']:.1f} FPS)"
        ]
        for stage, d in stats["stages"].items():
            lines.append(
                f"  {stage:8s}: mean={d['mean_ms']:6.2f} ms | p95={d['p95_ms']:6.2f} ms | max={d['max_ms']:6.2f} ms"
            )
        return "\n".join(lines)
