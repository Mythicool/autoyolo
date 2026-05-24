from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PendingClip:
    event_id: int
    output_path: Path
    frames: list[Any]
    post_frames_remaining: int


class RingClipBuffer:
    def __init__(self, seconds: float, fps: float) -> None:
        self.fps = max(1.0, fps)
        self.max_frames = max(1, int(seconds * self.fps))
        self.frames: deque[Any] = deque(maxlen=self.max_frames)
        self.pending: list[PendingClip] = []

    def add_frame(self, frame: Any) -> list[Path]:
        self.frames.append(frame.copy())
        completed: list[Path] = []
        still_pending: list[PendingClip] = []
        for clip in self.pending:
            if clip.post_frames_remaining > 0:
                clip.frames.append(frame.copy())
                clip.post_frames_remaining -= 1
                still_pending.append(clip)
            else:
                self._write_clip(clip)
                completed.append(clip.output_path)
        self.pending = still_pending
        return completed

    def trigger(self, event_id: int, output_path: Path, post_roll_seconds: float) -> None:
        post_frames = int(max(0.0, post_roll_seconds) * self.fps)
        self.pending.append(
            PendingClip(
                event_id=event_id,
                output_path=output_path,
                frames=[frame.copy() for frame in self.frames],
                post_frames_remaining=post_frames,
            )
        )

    def flush(self) -> list[Path]:
        completed: list[Path] = []
        for clip in self.pending:
            self._write_clip(clip)
            completed.append(clip.output_path)
        self.pending = []
        return completed

    def _write_clip(self, clip: PendingClip) -> None:
        if not clip.frames:
            return
        import cv2

        clip.output_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = clip.frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(clip.output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            return
        for frame in clip.frames:
            writer.write(frame)
        writer.release()
