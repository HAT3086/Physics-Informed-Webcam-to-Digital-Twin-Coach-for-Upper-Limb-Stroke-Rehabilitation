"""Threaded latest-frame camera capture to decouple USB webcam I/O from inference."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class ThreadedCameraCapture:
    """Continuously grabs the newest webcam frame in a daemon thread (1-slot buffer)."""

    def __init__(
        self,
        device_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.device_id = int(device_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()

        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._frame_seq: int = 0
        self._consumed_seq: int = 0
        self._dropped_frames: int = 0
        self._t0: float = 0.0
        self._failed: bool = False

    @property
    def dropped_frames(self) -> int:
        with self._cond:
            return self._dropped_frames

    def start(self) -> ThreadedCameraCapture:
        """Open the camera and start the background reader thread."""
        cap = cv2.VideoCapture(self.device_id)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open camera device {self.device_id}")

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._cap = cap
        self._t0 = time.perf_counter()
        self._stop_event.clear()
        self._failed = False
        self._thread = threading.Thread(target=self._reader_loop, name="camera-reader", daemon=True)
        self._thread.start()
        return self

    def _reader_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            ts = time.perf_counter() - self._t0
            if not ok:
                with self._cond:
                    self._failed = True
                    self._cond.notify_all()
                break
            with self._cond:
                if self._frame_seq > self._consumed_seq:
                    self._dropped_frames += 1
                self._latest_frame = frame
                self._latest_ts = ts
                self._frame_seq += 1
                self._cond.notify_all()

    def read(self, timeout_sec: float = 2.0) -> tuple[bool, np.ndarray | None, float]:
        """Wait for and return the newest unconsumed ``(ok, frame_bgr, timestamp_sec)``."""
        with self._cond:
            ready = self._cond.wait_for(
                lambda: (
                    self._frame_seq > self._consumed_seq
                    or self._failed
                    or self._stop_event.is_set()
                ),
                timeout=timeout_sec,
            )
            if not ready or self._latest_frame is None or self._frame_seq <= self._consumed_seq:
                return False, None, 0.0
            frame = self._latest_frame
            ts = self._latest_ts
            self._consumed_seq = self._frame_seq
            return True, frame, ts

    def stop(self) -> None:
        """Stop the background reader thread and release the camera."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> ThreadedCameraCapture:
        return self.start()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
