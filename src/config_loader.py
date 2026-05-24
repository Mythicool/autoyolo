from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "video_path": "videos/test_dashcam.mp4",
    "model_name": "yolo11n.pt",
    "tracker_type": "bytetrack.yaml",
    "confidence_threshold": 0.35,
    "vehicle_class_ids": [2, 3, 5, 7],
    "review_min_visible_seconds": 10.0,
    "review_min_confidence": 0.60,
    "output_folders": {
        "outputs": "outputs",
        "logs": "logs",
        "snapshots": "snapshots",
        "clips": "outputs/clips",
        "evidence": "outputs/evidence",
    },
    "event_clip_pre_roll_seconds": 3.0,
    "event_clip_post_roll_seconds": 3.0,
    "database": {
        "path": "data/vehicle_tracking.db",
    },
    "reid": {
        "enabled": True,
        "embedding_model": "opencv_color_texture_v1",
        "embedding_cache_dir": "data/embeddings",
        "similarity_threshold": 0.93,
        "top_k_matches": 5,
    },
    "review_score_weights": {
        "visible_duration": 0.25,
        "confidence": 0.20,
        "centeredness": 0.15,
        "box_size": 0.15,
        "repeated_frequency": 0.15,
        "zone_persistence": 0.10,
    },
    "dashboard": {
        "page_size": 25,
    },
    "reports": {
        "output_dir": "outputs/reports",
    },
    "zones": [],
}


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return deepcopy(DEFAULT_CONFIG)

    try:
        with config_path.open("r", encoding="utf-8") as file:
            loaded = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Config file is not valid JSON: {config_path} ({exc})") from exc

    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be an object: {config_path}")
    return deep_merge(DEFAULT_CONFIG, loaded)


def default_output_paths(config: dict[str, Any]) -> dict[str, Path]:
    folders = config.get("output_folders", {})
    outputs_dir = Path(folders.get("outputs", "outputs"))
    logs_dir = Path(folders.get("logs", "logs"))
    snapshots_dir = Path(folders.get("snapshots", "snapshots"))
    clips_dir = Path(folders.get("clips", str(outputs_dir / "clips")))
    evidence_dir = Path(folders.get("evidence", str(outputs_dir / "evidence")))

    return {
        "output_video": outputs_dir / "vehicle_tracking_annotated.mp4",
        "tracks_csv": logs_dir / "vehicle_tracks.csv",
        "summary_csv": logs_dir / "vehicle_track_summary.csv",
        "review_csv": logs_dir / "review_candidates.csv",
        "snapshots_dir": snapshots_dir,
        "clips_dir": clips_dir,
        "evidence_dir": evidence_dir,
    }
