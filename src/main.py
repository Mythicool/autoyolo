from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from config_loader import default_output_paths, load_config
from evidence import read_license_plate_from_crop, update_evidence_database
from reid.correlator import correlate_summary_csv
from reporting.reports import export_reports
from zones import Zone, load_zones, zone_for_point


VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

cv2 = None
pd = None
YOLO = None


@dataclass
class TrackAccumulator:
    track_id: int
    class_id: int
    class_name: str
    first_frame: int
    last_frame: int
    frames_seen: int = 0
    confidence_sum: float = 0.0
    best_confidence: float = -1.0
    best_score: float = -1.0
    best_crop: object | None = field(default=None, repr=False)
    best_box: tuple[int, int, int, int] | None = None
    centers: list[tuple[float, float]] = field(default_factory=list)
    box_areas: list[float] = field(default_factory=list)
    zones_seen: list[str] = field(default_factory=list)
    snapshot_path: str = ""
    clip_path: str = ""
    license_plate: str = ""
    license_plate_source: str = ""
    driver_label: str = ""
    repeated_event_count: int = 0

    def update(
        self,
        frame_number: int,
        confidence: float,
        crop: object | None,
        box: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
        center_x: float,
        center_y: float,
        zone: str,
    ) -> None:
        self.last_frame = frame_number
        self.frames_seen += 1
        self.confidence_sum += confidence
        self.centers.append((center_x, center_y))
        box_area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        self.box_areas.append(float(box_area))
        self.zones_seen.append(zone)

        score = score_crop(confidence, box, frame_width, frame_height)
        if crop is not None and crop.size > 0 and score > self.best_score:
            self.best_score = score
            self.best_confidence = confidence
            self.best_crop = crop.copy()
            self.best_box = box

    @property
    def avg_confidence(self) -> float:
        if self.frames_seen == 0:
            return 0.0
        return self.confidence_sum / self.frames_seen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO vehicle tracking on a dashcam video and export review artifacts."
    )
    parser.add_argument("--config", default="config.json", help="JSON config file.")
    parser.add_argument("--video", default=None, help="Input video path.")
    parser.add_argument("--model", default=None, help="YOLO model path or name.")
    parser.add_argument("--tracker", default=None, help="Ultralytics tracker YAML.")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence threshold.")
    parser.add_argument("--output-dir", default=None, help="Write all outputs under this folder.")
    parser.add_argument("--output-video", default=None)
    parser.add_argument("--tracks-csv", default=None)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--review-csv", default=None)
    parser.add_argument("--snapshots-dir", default=None)
    parser.add_argument("--clips-dir", default=None)
    parser.add_argument("--evidence-dir", default=None)
    parser.add_argument("--review-min-seconds", type=float, default=None)
    parser.add_argument("--review-min-confidence", type=float, default=None)
    parser.add_argument("--clip-pre-roll", type=float, default=None)
    parser.add_argument("--clip-post-roll", type=float, default=None)
    parser.add_argument("--save-snapshots", action="store_true", default=True)
    parser.add_argument("--no-snapshots", dest="save_snapshots", action="store_false")
    parser.add_argument("--save-clips", action="store_true")
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit after processing.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size. Lower is faster; higher may improve detection.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, 0, 0,1, etc. Auto uses CUDA when available.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display frames while processing. Press q to stop early.",
    )
    return parser.parse_args()


def ensure_parent_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def load_runtime_dependencies() -> bool:
    global cv2, pd, YOLO

    config_dir = Path("Ultralytics")
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir.resolve()))

    try:
        import cv2 as cv2_module
        import pandas as pandas_module
        from ultralytics import YOLO as yolo_class
    except Exception as exc:
        print(f"Could not load runtime dependency: {exc}")
        print("Install project dependencies with: pip install -r requirements.txt")
        return False

    cv2 = cv2_module
    pd = pandas_module
    YOLO = yolo_class
    return True


def clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    left = max(0, min(width - 1, int(round(x1))))
    top = max(0, min(height - 1, int(round(y1))))
    right = max(0, min(width, int(round(x2))))
    bottom = max(0, min(height, int(round(y2))))
    return left, top, right, bottom


def score_crop(confidence: float, box: tuple[int, int, int, int], width: int, height: int) -> float:
    left, top, right, bottom = box
    box_area = max(0, right - left) * max(0, bottom - top)
    frame_area = max(1, width * height)
    area_score = min(1.0, (box_area / frame_area) * 20.0)
    edge_margin = min(left, top, width - right, height - bottom)
    edge_score = 1.0 if edge_margin >= 8 else -0.5
    return confidence * 10.0 + area_score + edge_score


def open_video_metadata(video_path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()

    if fps <= 0:
        print("Video FPS could not be read. Falling back to 30 FPS for timing and output.")
        fps = 30.0
    if width <= 0 or height <= 0:
        raise RuntimeError("Could not read video dimensions.")

    return fps, width, height, frame_count


def format_time_for_filename(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    minutes = total_seconds // 60
    seconds_part = total_seconds % 60
    return f"{minutes:02d}m{seconds_part:02d}s"


def estimate_movement(track: TrackAccumulator, frame_width: int) -> str:
    if len(track.centers) < 5 or len(track.box_areas) < 5:
        return "unknown"

    first_x, first_y = track.centers[0]
    last_x, last_y = track.centers[-1]
    dx_ratio = (last_x - first_x) / max(1, frame_width)
    dy_ratio = (last_y - first_y) / max(1, frame_width)
    first_area = max(1.0, track.box_areas[0])
    area_change = (track.box_areas[-1] - first_area) / first_area

    if area_change >= 0.30:
        return "approaching"
    if area_change <= -0.30:
        return "receding"
    if dx_ratio >= 0.15:
        return "crossing_right"
    if dx_ratio <= -0.15:
        return "crossing_left"
    if abs(dx_ratio) < 0.05 and abs(dy_ratio) < 0.05 and abs(area_change) < 0.15:
        return "mostly_stationary"
    return "unknown"


def summarize_zones(zones_seen: list[str]) -> tuple[str, str, int, float]:
    cleaned = [zone for zone in zones_seen if zone]
    if not cleaned:
        return "unknown", "unknown", 0, 0.0

    zone_counts = Counter(cleaned)
    primary_zone, primary_count = zone_counts.most_common(1)[0]
    ordered_unique = list(dict.fromkeys(cleaned))
    zone_changes = 0
    previous = cleaned[0]
    for zone in cleaned[1:]:
        if zone != previous:
            zone_changes += 1
            previous = zone
    return primary_zone, "|".join(ordered_unique), zone_changes, primary_count / max(1, len(cleaned))


def average_centeredness(centers: list[tuple[float, float]], frame_width: int) -> float:
    if not centers:
        return 0.0
    half_width = max(1.0, frame_width / 2.0)
    frame_center_x = frame_width / 2.0
    scores = [max(0.0, 1.0 - abs(center_x - frame_center_x) / half_width) for center_x, _ in centers]
    return sum(scores) / len(scores)


def build_summary_rows(
    tracks: dict[int, TrackAccumulator],
    fps: float,
    frame_width: int,
    frame_height: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for track_id in sorted(tracks):
        track = tracks[track_id]
        start_seconds = track.first_frame / fps
        end_seconds = track.last_frame / fps
        visible_seconds = track.frames_seen / fps
        primary_zone, zones_seen, zone_changes, zone_persistence = summarize_zones(track.zones_seen)
        avg_box_area = sum(track.box_areas) / max(1, len(track.box_areas))
        avg_box_area_ratio = avg_box_area / max(1, frame_width * frame_height)
        rows.append(
            {
                "track_id": track.track_id,
                "class_name": track.class_name,
                "first_frame": track.first_frame,
                "last_frame": track.last_frame,
                "start_seconds": round(start_seconds, 3),
                "end_seconds": round(end_seconds, 3),
                "visible_seconds": round(visible_seconds, 3),
                "frames_seen": track.frames_seen,
                "avg_confidence": round(track.avg_confidence, 4),
                "avg_box_area": round(avg_box_area, 2),
                "avg_box_area_ratio": round(avg_box_area_ratio, 6),
                "avg_centeredness": round(average_centeredness(track.centers, frame_width), 4),
                "primary_zone": primary_zone,
                "zones_seen": zones_seen,
                "zone_changes": zone_changes,
                "zone_persistence": round(zone_persistence, 4),
                "movement_estimate": estimate_movement(track, frame_width),
                "license_plate": track.license_plate,
                "license_plate_source": track.license_plate_source,
                "driver_label": track.driver_label,
                "repeated_event_count": track.repeated_event_count,
                "global_vehicle_id": "",
                "similarity_score": 0.0,
                "match_status": "",
                "embedding_path": "",
                "embedding_model": "",
                "review_score": 0.0,
                "review_priority": "",
                "snapshot_path": track.snapshot_path,
                "clip_path": track.clip_path,
            }
        )
    return rows


def save_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    dataframe = pd.DataFrame(rows, columns=columns)
    dataframe.to_csv(path, index=False)


def save_snapshots(snapshots_dir: Path, tracks: dict[int, TrackAccumulator]) -> int:
    best_dir = snapshots_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for track in tracks.values():
        if track.best_crop is None:
            continue
        filename = f"track_{track.track_id:04d}_{track.class_name}_conf_{track.best_confidence:.2f}.jpg"
        output_path = best_dir / filename
        if cv2.imwrite(str(output_path), track.best_crop):
            track.snapshot_path = str(output_path)
            saved += 1
    return saved


def save_contact_sheet(snapshots_dir: Path, tracks: dict[int, TrackAccumulator]) -> Path | None:
    crops = [track for track in sorted(tracks.values(), key=lambda item: item.track_id) if track.best_crop is not None]
    if not crops:
        return None

    tile_width, tile_height = 220, 160
    columns = min(5, max(1, len(crops)))
    rows = (len(crops) + columns - 1) // columns
    sheet = 255 * np_ones((rows * tile_height, columns * tile_width, 3))

    for index, track in enumerate(crops):
        row = index // columns
        column = index % columns
        crop = track.best_crop
        resized = resize_with_padding(crop, tile_width, tile_height - 24)
        y = row * tile_height
        x = column * tile_width
        sheet[y : y + tile_height - 24, x : x + tile_width] = resized
        label = f"#{track.track_id} {track.class_name} {track.best_confidence:.2f}"
        cv2.putText(sheet, label, (x + 6, y + tile_height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)

    output_path = snapshots_dir / "review_contact_sheet.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)
    return output_path


def np_ones(shape: tuple[int, int, int]):
    import numpy as np

    return np.ones(shape, dtype=np.uint8)


def resize_with_padding(image: Any, target_width: int, target_height: int):
    import numpy as np

    canvas = 245 * np.ones((target_height, target_width, 3), dtype=np.uint8)
    height, width = image.shape[:2]
    scale = min(target_width / max(1, width), target_height / max(1, height))
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    x = (target_width - new_width) // 2
    y = (target_height - new_height) // 2
    canvas[y : y + new_height, x : x + new_width] = resized
    return canvas


def generate_event_clips(
    video_path: Path,
    clips_dir: Path,
    review_rows: list[dict[str, Any]],
    fps: float,
    width: int,
    height: int,
    frame_count: int,
    pre_roll_seconds: float,
    post_roll_seconds: float,
) -> dict[int, str]:
    if not review_rows:
        return {}

    clips_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Could not reopen video for clip generation: {video_path}")
        return {}

    clip_paths: dict[int, str] = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    try:
        for row in review_rows:
            track_id = int(row["track_id"])
            class_name = str(row["class_name"])
            first_frame = int(row["first_frame"])
            last_frame = int(row["last_frame"])
            start_frame = max(1, first_frame - int(round(pre_roll_seconds * fps)))
            end_frame = last_frame + int(round(post_roll_seconds * fps))
            if frame_count > 0:
                end_frame = min(frame_count, end_frame)

            start_seconds = start_frame / fps
            end_seconds = end_frame / fps
            filename = (
                f"track_{track_id:04d}_{class_name}_"
                f"{format_time_for_filename(start_seconds)}_to_{format_time_for_filename(end_seconds)}.mp4"
            )
            clip_path = clips_dir / filename
            writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                print(f"Could not write clip: {clip_path}")
                continue

            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
            current_frame = start_frame
            while current_frame <= end_frame:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(frame)
                current_frame += 1
            writer.release()
            clip_paths[track_id] = str(clip_path)
    finally:
        capture.release()

    return clip_paths


def resolve_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device

    try:
        import torch
    except ImportError:
        return "cpu"

    return "0" if torch.cuda.is_available() else "cpu"


def resolve_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    paths = default_output_paths(config)
    if args.output_dir:
        output_dir = Path(args.output_dir)
        paths = {
            "output_video": output_dir / "vehicle_tracking_annotated.mp4",
            "tracks_csv": output_dir / "logs" / "vehicle_tracks.csv",
            "summary_csv": output_dir / "logs" / "vehicle_track_summary.csv",
            "review_csv": output_dir / "logs" / "review_candidates.csv",
            "snapshots_dir": output_dir / "snapshots",
            "clips_dir": output_dir / "clips",
            "evidence_dir": output_dir / "evidence",
        }

    for attr, key in [
        ("output_video", "output_video"),
        ("tracks_csv", "tracks_csv"),
        ("summary_csv", "summary_csv"),
        ("review_csv", "review_csv"),
        ("snapshots_dir", "snapshots_dir"),
        ("clips_dir", "clips_dir"),
        ("evidence_dir", "evidence_dir"),
    ]:
        value = getattr(args, attr, None)
        if value:
            paths[key] = Path(value)

    return {
        "video_path": Path(args.video or config["video_path"]),
        "model": args.model or config["model_name"],
        "tracker": args.tracker or config["tracker_type"],
        "conf": args.conf if args.conf is not None else float(config["confidence_threshold"]),
        "vehicle_class_ids": [int(value) for value in config["vehicle_class_ids"]],
        "review_min_seconds": (
            args.review_min_seconds
            if args.review_min_seconds is not None
            else float(config["review_min_visible_seconds"])
        ),
        "review_min_confidence": (
            args.review_min_confidence
            if args.review_min_confidence is not None
            else float(config["review_min_confidence"])
        ),
        "clip_pre_roll": (
            args.clip_pre_roll
            if args.clip_pre_roll is not None
            else float(config["event_clip_pre_roll_seconds"])
        ),
        "clip_post_roll": (
            args.clip_post_roll
            if args.clip_post_roll is not None
            else float(config["event_clip_post_roll_seconds"])
        ),
        "zones": load_zones(config.get("zones", [])),
        "database_path": Path(config.get("database", {}).get("path", "data/vehicle_tracking.db")),
        "reid": config.get("reid", {}),
        "review_score_weights": config.get("review_score_weights", {}),
        "reports": config.get("reports", {}),
        **paths,
    }


def run_tracking(args: argparse.Namespace, config: dict[str, Any] | None = None) -> int:
    try:
        config = config or load_config(Path(args.config))
        settings = resolve_settings(args, config)
    except ValueError as exc:
        print(exc)
        return 1

    video_path = settings["video_path"]
    output_video_path = settings["output_video"]
    tracks_csv_path = settings["tracks_csv"]
    summary_csv_path = settings["summary_csv"]
    review_csv_path = settings["review_csv"]
    snapshots_dir = settings["snapshots_dir"]
    clips_dir = settings["clips_dir"]
    evidence_dir = settings["evidence_dir"]
    zones: list[Zone] = settings["zones"]

    ensure_parent_dirs([output_video_path, tracks_csv_path, summary_csv_path, review_csv_path])
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        print(f"Input video not found: {video_path}")
        print("Place a dashcam video at videos/test_dashcam.mp4 or pass --video.")
        return 1

    if not load_runtime_dependencies():
        return 1

    fps, width, height, frame_count = open_video_metadata(video_path)
    print(f"Video: {video_path}")
    print(f"Metadata: {width}x{height}, {fps:.2f} FPS, {frame_count or 'unknown'} frames")
    print(f"Loading YOLO model: {settings['model']}")
    model = YOLO(settings["model"])
    device = resolve_device(args.device)
    print(f"Inference device: {device}", flush=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video writer: {output_video_path}")

    track_rows: list[dict[str, Any]] = []
    tracks: dict[int, TrackAccumulator] = {}

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        writer.release()
        raise RuntimeError(f"Could not reopen video for frame processing: {video_path}")

    class_ids = [class_id for class_id in settings["vehicle_class_ids"] if class_id in VEHICLE_CLASSES]
    print(
        f"Tracking with {settings['tracker']}, conf={settings['conf']}, imgsz={args.imgsz}, "
        f"classes={[VEHICLE_CLASSES[class_id] for class_id in class_ids]}",
        flush=True,
    )

    processed_frames = 0
    detections_logged = 0

    try:
        frame_index = 0
        while True:
            ok, original_frame = capture.read()
            if not ok:
                break

            frame_index += 1
            processed_frames = frame_index

            results = model.track(
                source=original_frame,
                tracker=settings["tracker"],
                conf=settings["conf"],
                classes=class_ids,
                imgsz=args.imgsz,
                device=device,
                persist=True,
                verbose=False,
            )
            if not results:
                writer.write(original_frame)
                continue

            result = results[0]
            annotated_frame = result.plot()
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                ids = boxes.id
                xyxy = boxes.xyxy
                classes = boxes.cls
                confidences = boxes.conf

                for detection_index in range(len(boxes)):
                    if ids is None:
                        continue

                    track_id_value = ids[detection_index].item()
                    if track_id_value is None:
                        continue

                    track_id = int(track_id_value)
                    class_id = int(classes[detection_index].item())
                    if class_id not in VEHICLE_CLASSES:
                        continue

                    confidence = float(confidences[detection_index].item())
                    x1, y1, x2, y2 = [float(value) for value in xyxy[detection_index].tolist()]
                    left, top, right, bottom = clamp_box(x1, y1, x2, y2, width, height)
                    center_x = (x1 + x2) / 2.0
                    center_y = (y1 + y2) / 2.0
                    zone = zone_for_point(center_x, center_y, zones, width, height)
                    crop = None
                    if right > left and bottom > top:
                        crop = original_frame[top:bottom, left:right]

                    class_name = VEHICLE_CLASSES[class_id]
                    if track_id not in tracks:
                        tracks[track_id] = TrackAccumulator(
                            track_id=track_id,
                            class_id=class_id,
                            class_name=class_name,
                            first_frame=frame_index,
                            last_frame=frame_index,
                        )
                    tracks[track_id].update(
                        frame_index,
                        confidence,
                        crop,
                        (left, top, right, bottom),
                        width,
                        height,
                        center_x,
                        center_y,
                        zone,
                    )

                    track_rows.append(
                        {
                            "frame": frame_index,
                            "track_id": track_id,
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": round(confidence, 4),
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                            "center_x": round(center_x, 2),
                            "center_y": round(center_y, 2),
                            "zone": zone,
                        }
                    )
                    detections_logged += 1

            writer.write(annotated_frame)

            if args.show:
                cv2.imshow("Vehicle tracking", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped early by user.")
                    break

            if frame_index == 1 or frame_index % 100 == 0:
                print(
                    f"Processed {frame_index} frames, "
                    f"{len(tracks)} active/seen tracks, {detections_logged} detections logged",
                    flush=True,
                )
    finally:
        capture.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    snapshots_saved = 0
    contact_sheet_path = None
    if args.save_snapshots:
        snapshots_saved = save_snapshots(snapshots_dir, tracks)
        contact_sheet_path = save_contact_sheet(snapshots_dir, tracks)

    for track in tracks.values():
        plate, source = read_license_plate_from_crop(track.best_crop)
        track.license_plate = plate
        track.license_plate_source = source

    summary_rows = build_summary_rows(tracks, fps, width, height)
    review_rows = [
        row
        for row in summary_rows
        if row["visible_seconds"] >= settings["review_min_seconds"]
        and row["avg_confidence"] >= settings["review_min_confidence"]
    ]

    if args.save_clips:
        clip_paths = generate_event_clips(
            video_path,
            clips_dir,
            review_rows,
            fps,
            width,
            height,
            frame_count,
            settings["clip_pre_roll"],
            settings["clip_post_roll"],
        )
        for track_id, clip_path in clip_paths.items():
            tracks[track_id].clip_path = clip_path
        summary_rows = build_summary_rows(tracks, fps, width, height)
        review_rows = [
            row
            for row in summary_rows
            if row["visible_seconds"] >= settings["review_min_seconds"]
            and row["avg_confidence"] >= settings["review_min_confidence"]
        ]

    repeat_counts = update_evidence_database(summary_rows, video_path, evidence_dir)
    for track_id, repeat_count in repeat_counts.items():
        if track_id in tracks:
            tracks[track_id].repeated_event_count = repeat_count
    summary_rows = build_summary_rows(tracks, fps, width, height)
    review_rows = [
        row
        for row in summary_rows
        if row["visible_seconds"] >= settings["review_min_seconds"]
        and row["avg_confidence"] >= settings["review_min_confidence"]
    ]

    track_columns = [
        "frame",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "center_x",
        "center_y",
        "zone",
    ]
    summary_columns = [
        "track_id",
        "class_name",
        "first_frame",
        "last_frame",
        "start_seconds",
        "end_seconds",
        "visible_seconds",
        "frames_seen",
        "avg_confidence",
        "avg_box_area",
        "avg_box_area_ratio",
        "avg_centeredness",
        "primary_zone",
        "zones_seen",
        "zone_changes",
        "zone_persistence",
        "movement_estimate",
        "license_plate",
        "license_plate_source",
        "driver_label",
        "repeated_event_count",
        "global_vehicle_id",
        "similarity_score",
        "match_status",
        "embedding_path",
        "embedding_model",
        "review_score",
        "review_priority",
        "snapshot_path",
        "clip_path",
    ]

    save_csv(tracks_csv_path, track_rows, track_columns)
    save_csv(summary_csv_path, summary_rows, summary_columns)
    save_csv(review_csv_path, review_rows, summary_columns)

    correlation_result = {"tracks": 0, "auto_matches": 0, "new_vehicles": 0, "skipped": 0}
    reid_config = settings["reid"]
    if reid_config.get("enabled", True):
        output_root = output_video_path.parent
        if output_root.name == "outputs":
            output_root = Path(".")
        correlation_result = correlate_summary_csv(
            summary_csv=summary_csv_path,
            review_csv=review_csv_path,
            video_path=video_path,
            output_root=output_root,
            db_path=settings["database_path"],
            embedding_cache_dir=Path(reid_config.get("embedding_cache_dir", "data/embeddings")),
            embedding_model=str(reid_config.get("embedding_model", "opencv_color_texture_v1")),
            similarity_threshold=float(reid_config.get("similarity_threshold", 0.86)),
            review_min_seconds=settings["review_min_seconds"],
            review_min_confidence=settings["review_min_confidence"],
            review_weights=settings["review_score_weights"],
        )
        try:
            reports_dir = Path(settings["reports"].get("output_dir", "outputs/reports"))
            export_reports(settings["database_path"], reports_dir)
        except Exception as exc:
            print(f"Report export skipped: {exc}")

    print("Done.")
    print(f"Frames processed: {processed_frames}")
    print(f"Detections logged: {detections_logged}")
    print(f"Tracks summarized: {len(summary_rows)}")
    print(f"Review candidates: {len(review_rows)}")
    print(f"Snapshots saved: {snapshots_saved}")
    if contact_sheet_path:
        print(f"Contact sheet: {contact_sheet_path}")
    print(f"Annotated video: {output_video_path}")
    print(f"Frame log CSV: {tracks_csv_path}")
    print(f"Track summary CSV: {summary_csv_path}")
    print(f"Review candidates CSV: {review_csv_path}")
    print(f"Snapshots directory: {snapshots_dir / 'best'}")
    print(f"Clips directory: {clips_dir}")
    print(f"Evidence directory: {evidence_dir}")
    if reid_config.get("enabled", True):
        print(
            "ReID correlation: "
            f"{correlation_result['auto_matches']} auto matches, "
            f"{correlation_result['new_vehicles']} new persistent vehicles, "
            f"{correlation_result['skipped']} skipped"
        )
        print(f"SQLite database: {settings['database_path']}")

    if args.dashboard:
        print("Launching dashboard. Stop it with Ctrl+C when finished.")
        subprocess.run(["streamlit", "run", "src/dashboard.py"], check=False)
    return 0


def main() -> int:
    args = parse_args()
    return run_tracking(args)


if __name__ == "__main__":
    raise SystemExit(main())
