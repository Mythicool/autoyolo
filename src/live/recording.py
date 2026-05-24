from __future__ import annotations

from pathlib import Path
from typing import Any

from database.store import utc_now


class SegmentRecorder:
    def __init__(self, root: Path, camera_id: str, fps: float, segment_seconds: float) -> None:
        self.root = root / camera_id
        self.camera_id = camera_id
        self.fps = max(1.0, fps)
        self.segment_seconds = max(10.0, segment_seconds)
        self.writer = None
        self.segment_started_monotonic = 0.0
        self.current_path: Path | None = None

    def add_frame(self, frame: Any, now_monotonic: float) -> Path | None:
        import cv2

        if self.writer is None or now_monotonic - self.segment_started_monotonic >= self.segment_seconds:
            self.close()
            self.root.mkdir(parents=True, exist_ok=True)
            timestamp = utc_now().replace(":", "").replace("-", "")
            self.current_path = self.root / f"{self.camera_id}_{timestamp}.mp4"
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(
                str(self.current_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (width, height),
            )
            self.segment_started_monotonic = now_monotonic

        if self.writer is not None and self.writer.isOpened():
            self.writer.write(frame)
            return self.current_path
        return None

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
