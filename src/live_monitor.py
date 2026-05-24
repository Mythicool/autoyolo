from __future__ import annotations

import argparse
import logging
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from database.store import (
    connect,
    create_global_vehicle,
    end_live_session,
    insert_live_event,
    insert_reconnect,
    insert_runtime_metric,
    start_live_session,
    upsert_camera_state,
    utc_now,
)
from live.config import load_live_config
from live.events import LiveTrackState, maybe_events
from live.hooks import send_webhook
from live.ring_buffer import RingClipBuffer
from live.recording import SegmentRecorder
from live.storage import prune_storage
from reid.correlator import load_representatives, top_matches
from reid.embeddings import get_or_create_embedding
from zones import load_zones, zone_for_point


VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class FramePacket:
    frame: Any
    frame_number: int
    captured_at: float


def setup_logging(path: Path, level: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
        handlers=[
            logging.FileHandler(path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def source_for_opencv(source: Any) -> Any:
    text = str(source)
    if text.isdigit():
        return int(text)
    return text


def resize_frame(frame: Any, scale_width: int | None) -> Any:
    if not scale_width or scale_width <= 0:
        return frame
    import cv2

    height, width = frame.shape[:2]
    if width <= scale_width:
        return frame
    scale = scale_width / width
    return cv2.resize(frame, (scale_width, int(height * scale)), interpolation=cv2.INTER_AREA)


class CameraReader(threading.Thread):
    def __init__(
        self,
        camera: dict[str, Any],
        frame_queue: queue.Queue[FramePacket],
        stop_event: threading.Event,
        session_id: int,
        db_path: Path,
    ) -> None:
        super().__init__(name=f"reader-{camera['camera_id']}", daemon=True)
        self.camera = camera
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        self.session_id = session_id
        self.db_path = db_path
        self.frames_read = 0
        self.dropped_frames = 0
        self.reconnect_attempts = 0
        self.last_error = ""

    def run(self) -> None:
        import cv2

        camera_id = self.camera["camera_id"]
        source = self.camera["source"]
        source_type = str(self.camera.get("source_type", "")).lower()
        fps_limit = float(self.camera.get("fps_limit", 10.0))
        scale_width = int(self.camera.get("scale_width", 0) or 0)
        loop = bool(self.camera.get("loop", False))
        simulate_realtime = bool(self.camera.get("simulate_realtime", False))
        min_interval = 1.0 / max(0.1, fps_limit)
        connection = connect(self.db_path)

        while not self.stop_event.is_set():
            if source_type == "mock" or str(source).lower() == "mock":
                self._run_mock_stream(connection, min_interval, scale_width)
                continue

            capture = cv2.VideoCapture(source_for_opencv(source))
            if not capture.isOpened():
                self.last_error = f"Could not open source: {source}"
                self.reconnect_attempts += 1
                insert_reconnect(connection, self.session_id, camera_id, str(source), self.last_error, self.reconnect_attempts)
                connection.commit()
                self._write_state(connection, "reconnecting")
                time.sleep(3.0)
                continue
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self._write_state(connection, "connected")
            last_emit = 0.0
            frame_number = 0
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    if loop:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self.last_error = "Stream ended or frame read failed"
                    break

                frame_number += 1
                self.frames_read += 1
                now = time.monotonic()
                if now - last_emit < min_interval:
                    if simulate_realtime:
                        time.sleep(min_interval - (now - last_emit))
                    continue
                last_emit = time.monotonic()

                frame = resize_frame(frame, scale_width)
                packet = FramePacket(frame=frame, frame_number=frame_number, captured_at=time.time())
                try:
                    self.frame_queue.put_nowait(packet)
                except queue.Full:
                    self.dropped_frames += 1

                if self.frames_read % 100 == 0:
                    self._write_state(connection, "connected")

            capture.release()
            self.reconnect_attempts += 1
            insert_reconnect(connection, self.session_id, camera_id, str(source), self.last_error, self.reconnect_attempts)
            connection.commit()
            self._write_state(connection, "reconnecting")
            time.sleep(2.0)

        self._write_state(connection, "stopped")
        connection.close()

    def _run_mock_stream(self, connection, min_interval: float, scale_width: int) -> None:
        import cv2
        import numpy as np

        self._write_state(connection, "connected")
        frame_number = 0
        while not self.stop_event.is_set():
            frame_number += 1
            self.frames_read += 1
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            x = 100 + (frame_number * 8) % 900
            cv2.rectangle(frame, (x, 360), (x + 180, 470), (50, 180, 220), -1)
            cv2.putText(frame, "MOCK VEHICLE", (x + 10, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
            frame = resize_frame(frame, scale_width)
            try:
                self.frame_queue.put_nowait(FramePacket(frame=frame, frame_number=frame_number, captured_at=time.time()))
            except queue.Full:
                self.dropped_frames += 1
            if self.frames_read % 100 == 0:
                self._write_state(connection, "connected")
            time.sleep(min_interval)

    def _write_state(self, connection, status: str) -> None:
        upsert_camera_state(
            connection,
            {
                "camera_id": self.camera["camera_id"],
                "session_id": self.session_id,
                "friendly_name": self.camera.get("friendly_name", self.camera["camera_id"]),
                "source": str(self.camera.get("source", "")),
                "enabled": int(self.camera.get("enabled", True)),
                "status": status,
                "last_frame_at": utc_now(),
                "last_error": self.last_error,
                "reconnect_attempts": self.reconnect_attempts,
                "frames_read": self.frames_read,
                "dropped_frames": self.dropped_frames,
            },
        )
        connection.commit()


class CameraProcessor(threading.Thread):
    def __init__(
        self,
        camera: dict[str, Any],
        model_config: dict[str, Any],
        reid_config: dict[str, Any],
        event_config: dict[str, Any],
        clip_config: dict[str, Any],
        recording_config: dict[str, Any],
        hooks_config: dict[str, Any],
        frame_queue: queue.Queue[FramePacket],
        stop_event: threading.Event,
        session_id: int,
        db_path: Path,
    ) -> None:
        super().__init__(name=f"processor-{camera['camera_id']}", daemon=True)
        self.camera = camera
        self.model_config = model_config
        self.reid_config = reid_config
        self.event_config = event_config
        self.clip_config = clip_config
        self.recording_config = recording_config
        self.hooks_config = hooks_config
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        self.session_id = session_id
        self.db_path = db_path
        self.tracks: dict[int, LiveTrackState] = {}
        self.frames_processed = 0
        self.last_metric_at = 0.0

    def run(self) -> None:
        import cv2
        from ultralytics import YOLO

        camera_id = self.camera["camera_id"]
        output_dir = Path(self.camera.get("output_dir", f"outputs/live/{camera_id}"))
        snapshots_dir = output_dir / "snapshots"
        clips_dir = output_dir / "clips"
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        clips_dir.mkdir(parents=True, exist_ok=True)

        connection = connect(self.db_path)
        zones = load_zones(self.camera.get("zones", []))
        representatives = load_representatives(connection, str(self.reid_config.get("embedding_model", "opencv_color_texture_v1")))
        device = resolve_device(str(self.model_config.get("device", "auto")))
        model = YOLO(str(self.model_config.get("name", "yolo11n.pt")))
        class_ids = [int(value) for value in self.model_config.get("vehicle_class_ids", [2, 3, 5, 7])]
        clip_buffer = RingClipBuffer(
            seconds=float(self.clip_config.get("pre_roll_seconds", 10.0)),
            fps=float(self.clip_config.get("fps", self.camera.get("fps_limit", 10.0))),
        )
        recording_mode = str(self.recording_config.get("mode", "event_only")).lower()
        segment_recorder = None
        if recording_mode in {"always", "rolling_archive"}:
            segment_recorder = SegmentRecorder(
                Path(self.recording_config.get("root", "recordings")),
                camera_id,
                float(self.clip_config.get("fps", self.camera.get("fps_limit", 10.0))),
                float(self.recording_config.get("segment_seconds", 300)),
            )

        while not self.stop_event.is_set():
            try:
                packet = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                self._cleanup_stale_tracks(time.monotonic())
                continue
            while True:
                try:
                    packet = self.frame_queue.get_nowait()
                except queue.Empty:
                    break

            frame = packet.frame
            height, width = frame.shape[:2]
            started = time.perf_counter()
            results = model.track(
                source=frame,
                tracker=str(self.model_config.get("tracker", "bytetrack.yaml")),
                conf=float(self.model_config.get("confidence", 0.35)),
                classes=class_ids,
                imgsz=int(self.model_config.get("imgsz", 640)),
                device=device,
                half=bool(self.model_config.get("half", False)) and device != "cpu",
                persist=True,
                verbose=False,
            )
            inference_ms = (time.perf_counter() - started) * 1000.0
            now_monotonic = time.monotonic()
            if segment_recorder is not None:
                segment_recorder.add_frame(frame, now_monotonic)
            completed_clips = clip_buffer.add_frame(frame)
            for clip_path in completed_clips:
                logging.info("Clip saved: %s", clip_path)

            detections = 0
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                ids = boxes.id
                if ids is not None:
                    for index in range(len(boxes)):
                        class_id = int(boxes.cls[index].item())
                        if class_id not in VEHICLE_CLASSES:
                            continue
                        track_id = int(ids[index].item())
                        confidence = float(boxes.conf[index].item())
                        x1, y1, x2, y2 = [float(value) for value in boxes.xyxy[index].tolist()]
                        center_x = (x1 + x2) / 2.0
                        center_y = (y1 + y2) / 2.0
                        zone = zone_for_point(center_x, center_y, zones, width, height)
                        box_area_ratio = max(0.0, (x2 - x1) * (y2 - y1) / max(1, width * height))
                        centeredness = max(0.0, 1.0 - abs(center_x - width / 2.0) / max(1, width / 2.0))
                        state = self.tracks.get(track_id)
                        if state is None:
                            state = LiveTrackState(
                                track_id=track_id,
                                class_name=VEHICLE_CLASSES[class_id],
                                first_seen_monotonic=now_monotonic,
                                last_seen_monotonic=now_monotonic,
                                first_seen_wall=utc_now(),
                                current_zone=zone,
                                zone_since_monotonic=now_monotonic,
                            )
                            self.tracks[track_id] = state
                        state.update(now_monotonic, confidence, zone, box_area_ratio, centeredness)
                        detections += 1

                        events = maybe_events(camera_id, state, now_monotonic, self.event_config)
                        for event in events:
                            snapshot_path = self._save_snapshot(frame, x1, y1, x2, y2, snapshots_dir, track_id, event["event_type"])
                            global_vehicle_id = ""
                            similarity_score = 0.0
                            if snapshot_path and bool(self.reid_config.get("enabled", True)):
                                try:
                                    embedding, cache_path, _cached = get_or_create_embedding(
                                        snapshot_path,
                                        Path(self.reid_config.get("embedding_cache_dir", "data/embeddings")),
                                        str(self.reid_config.get("embedding_model", "opencv_color_texture_v1")),
                                    )
                                    matches = top_matches(embedding, representatives, state.class_name)
                                    best = matches[0] if matches else None
                                    if best and float(best["similarity_score"]) >= float(self.reid_config.get("similarity_threshold", 0.93)):
                                        global_vehicle_id = str(best["candidate_global_vehicle_id"])
                                        similarity_score = float(best["similarity_score"])
                                    else:
                                        global_vehicle_id = create_global_vehicle(connection, state.class_name, str(snapshot_path), str(cache_path))
                                        representatives.append(
                                            {
                                                "global_vehicle_id": global_vehicle_id,
                                                "class_name": state.class_name,
                                                "snapshot_path": str(snapshot_path),
                                                "embedding_path": str(cache_path),
                                                "embedding": embedding,
                                            }
                                        )
                                except Exception as exc:
                                    logging.warning("Live ReID failed for %s: %s", snapshot_path, exc)
                            event.update(
                                {
                                    "session_id": self.session_id,
                                    "global_vehicle_id": global_vehicle_id,
                                    "similarity_score": similarity_score,
                                    "snapshot_path": str(snapshot_path) if snapshot_path else "",
                                    "dedupe_key": f"{camera_id}:{track_id}:{event['event_type']}",
                                    "created_at": utc_now(),
                                }
                            )
                            event_id = insert_live_event(connection, event)
                            connection.commit()
                            if bool(self.clip_config.get("enabled", True)):
                                clip_path = clips_dir / f"event_{event_id:06d}_{camera_id}_{event['event_type']}.mp4"
                                clip_buffer.trigger(event_id, clip_path, float(self.clip_config.get("post_roll_seconds", 20.0)))
                                connection.execute("UPDATE live_events SET clip_path = ? WHERE event_id = ?", (str(clip_path), event_id))
                                connection.commit()
                            send_webhook(str(self.hooks_config.get("webhook_url", "")), event)

            self.frames_processed += 1
            latency_ms = max(0.0, (time.time() - packet.captured_at) * 1000.0)
            if time.monotonic() - self.last_metric_at >= 5.0:
                self.last_metric_at = time.monotonic()
                upsert_camera_state(
                    connection,
                    {
                        "camera_id": camera_id,
                        "session_id": self.session_id,
                        "friendly_name": self.camera.get("friendly_name", camera_id),
                        "source": str(self.camera.get("source", "")),
                        "enabled": 1,
                        "status": "processing",
                        "last_frame_at": utc_now(),
                        "frames_processed": self.frames_processed,
                        "current_fps": float(self.camera.get("fps_limit", 0) or 0),
                        "latency_ms": round(latency_ms, 2),
                    },
                )
                insert_runtime_metric(connection, self.session_id, camera_id, "inference_ms", inference_ms)
                insert_runtime_metric(connection, self.session_id, camera_id, "detections", detections)
                insert_runtime_metric(connection, self.session_id, camera_id, "latency_ms", latency_ms)
                connection.commit()

        for clip_path in clip_buffer.flush():
            logging.info("Clip saved during shutdown: %s", clip_path)
        if segment_recorder is not None:
            segment_recorder.close()
        connection.close()

    def _save_snapshot(self, frame: Any, x1: float, y1: float, x2: float, y2: float, output_dir: Path, track_id: int, event_type: str) -> Path | None:
        import cv2

        height, width = frame.shape[:2]
        left = max(0, min(width - 1, int(round(x1))))
        top = max(0, min(height - 1, int(round(y1))))
        right = max(0, min(width, int(round(x2))))
        bottom = max(0, min(height, int(round(y2))))
        if right <= left or bottom <= top:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{utc_now().replace(':', '').replace('-', '')}_track_{track_id}_{event_type}.jpg"
        if cv2.imwrite(str(path), frame[top:bottom, left:right]):
            return path
        return None

    def _cleanup_stale_tracks(self, now_monotonic: float) -> None:
        stale_ids = [track_id for track_id, state in self.tracks.items() if now_monotonic - state.last_seen_monotonic > 120.0]
        for track_id in stale_ids:
            self.tracks.pop(track_id, None)


def resolve_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "0" if torch.cuda.is_available() else "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run near-real-time local vehicle monitoring.")
    parser.add_argument("--config", default="config/live_config.yaml")
    parser.add_argument("--duration-seconds", type=float, default=0.0, help="Stop automatically after this many seconds. 0 runs until Ctrl+C.")
    parser.add_argument("--stress-test", action="store_true", help="Run with configured file streams for a short validation-friendly duration.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = load_live_config(config_path)
    setup_logging(Path(config.get("logging", {}).get("system_log", "logs/system.log")), str(config.get("logging", {}).get("level", "INFO")))

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("Ultralytics").resolve()))
    Path("Ultralytics").mkdir(parents=True, exist_ok=True)

    db_path = Path(config.get("database", {}).get("path", "data/vehicle_tracking.db"))
    connection = connect(db_path)
    session_id = start_live_session(connection, config_path, str(config.get("profile", "balanced")))
    connection.close()
    logging.info("Started live session %s", session_id)

    stop_event = threading.Event()

    def request_stop(_signum=None, _frame=None) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    queues: list[queue.Queue[FramePacket]] = []
    threads: list[threading.Thread] = []
    enabled_cameras = [camera for camera in config.get("cameras", []) if camera.get("enabled", True)]
    for camera in enabled_cameras:
        frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=2)
        queues.append(frame_queue)
        reader = CameraReader(camera, frame_queue, stop_event, session_id, db_path)
        processor = CameraProcessor(
            camera,
            config.get("model", {}),
            config.get("reid", {}),
            config.get("events", {}),
            config.get("clips", {}),
            config.get("recording", {}),
            config.get("hooks", {}),
            frame_queue,
            stop_event,
            session_id,
            db_path,
        )
        reader.start()
        processor.start()
        threads.extend([reader, processor])

    duration = 15.0 if args.stress_test and args.duration_seconds <= 0 else args.duration_seconds
    started = time.monotonic()
    storage_last_pruned = 0.0
    try:
        while not stop_event.is_set():
            if duration > 0 and time.monotonic() - started >= duration:
                stop_event.set()
                break
            if time.monotonic() - storage_last_pruned >= 60.0:
                storage_last_pruned = time.monotonic()
                recording = config.get("recording", {})
                removed_files, removed_bytes = prune_storage(
                    Path(recording.get("root", "recordings")),
                    float(recording.get("max_storage_mb", 2048)),
                    float(recording.get("retention_days", 14)),
                )
                if removed_files:
                    logging.info("Pruned %s recording files (%s bytes)", removed_files, removed_bytes)
            time.sleep(0.5)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=5.0)
        connection = connect(db_path)
        end_live_session(connection, session_id, "stopped")
        connection.close()
        logging.info("Stopped live session %s", session_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
