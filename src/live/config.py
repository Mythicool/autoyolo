from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_LIVE_CONFIG: dict[str, Any] = {
    "profile": "balanced",
    "database": {"path": "data/vehicle_tracking.db"},
    "model": {
        "name": "yolo11n.pt",
        "tracker": "bytetrack.yaml",
        "confidence": 0.35,
        "imgsz": 640,
        "device": "auto",
        "half": True,
        "vehicle_class_ids": [2, 3, 5, 7],
    },
    "reid": {
        "enabled": True,
        "embedding_model": "opencv_color_texture_v1",
        "embedding_cache_dir": "data/embeddings",
        "similarity_threshold": 0.93,
    },
    "events": {
        "visible_seconds": 10.0,
        "same_zone_seconds": 20.0,
        "close_box_area_ratio": 0.18,
        "high_review_score": 70.0,
        "cooldown_seconds": 60.0,
    },
    "clips": {
        "enabled": True,
        "pre_roll_seconds": 10.0,
        "post_roll_seconds": 20.0,
        "fps": 15.0,
    },
    "recording": {
        "mode": "event_only",
        "root": "recordings",
        "max_storage_mb": 2048,
        "retention_days": 14,
        "segment_seconds": 300,
    },
    "logging": {"system_log": "logs/system.log", "level": "INFO"},
    "profiles": {},
    "cameras": [],
    "hooks": {"webhook_url": "", "desktop_notifications": False},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_live_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return deepcopy(DEFAULT_LIVE_CONFIG)
    with path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"Live config root must be an object: {path}")
    config = deep_merge(DEFAULT_LIVE_CONFIG, loaded)
    apply_profile(config)
    return config


def apply_profile(config: dict[str, Any]) -> None:
    profile_name = str(config.get("profile", "balanced"))
    profile = config.get("profiles", {}).get(profile_name, {})
    if not isinstance(profile, dict):
        return
    model = config.setdefault("model", {})
    if "model_name" in profile:
        model["name"] = profile["model_name"]
    if "imgsz" in profile:
        model["imgsz"] = profile["imgsz"]
    for camera in config.get("cameras", []):
        if "fps_limit" in profile:
            camera.setdefault("fps_limit", profile["fps_limit"])
        if "scale_width" in profile:
            camera.setdefault("scale_width", profile["scale_width"])
