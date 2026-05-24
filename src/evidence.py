from __future__ import annotations

import re
from pathlib import Path
from typing import Any


EVENT_COLUMNS = [
    "event_id",
    "video_name",
    "track_id",
    "class_name",
    "license_plate",
    "license_plate_source",
    "driver_label",
    "start_seconds",
    "end_seconds",
    "visible_seconds",
    "avg_confidence",
    "primary_zone",
    "movement_estimate",
    "repeated_event_count",
    "snapshot_path",
    "clip_path",
]

IDENTITY_COLUMNS = [
    "license_plate",
    "driver_label",
    "event_count",
    "first_video",
    "last_video",
    "last_snapshot_path",
    "notes",
]


def clean_plate_text(text: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    if 4 <= len(cleaned) <= 10:
        return cleaned
    return ""


def read_license_plate_from_crop(crop: Any) -> tuple[str, str]:
    if crop is None or getattr(crop, "size", 0) == 0:
        return "", "no_crop"

    try:
        import cv2
        import pytesseract
    except ImportError:
        return "", "ocr_unavailable"

    height = crop.shape[0]
    plate_region = crop[int(height * 0.45) :, :]
    if plate_region.size == 0:
        return "", "no_plate_region"

    gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 7, 35, 35)
    _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    try:
        text = pytesseract.image_to_string(
            thresholded,
            config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        )
    except Exception:
        return "", "ocr_error"

    return clean_plate_text(text), "ocr"


def load_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []

    import pandas as pd

    dataframe = pd.read_csv(path, dtype=str).fillna("")
    return dataframe.to_dict(orient="records")


def write_csv_dicts(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows, columns=columns)
    dataframe.to_csv(path, index=False)


def update_evidence_database(
    rows: list[dict[str, Any]],
    video_path: Path,
    evidence_dir: Path,
) -> dict[int, int]:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    event_log_path = evidence_dir / "vehicle_events.csv"
    identity_db_path = evidence_dir / "vehicle_identity_db.csv"

    incoming_event_ids = {
        f"{video_path.stem}_track_{int(row['track_id']):04d}"
        for row in rows
        if str(row.get("track_id", "")).strip()
    }
    existing_events = [
        row
        for row in load_csv_dicts(event_log_path)
        if row.get("event_id", "") not in incoming_event_ids
    ]
    existing_identities = {
        row.get("license_plate", ""): row
        for row in load_csv_dicts(identity_db_path)
        if row.get("license_plate", "")
    }

    plate_counts: dict[str, int] = {}
    for event in existing_events:
        plate = event.get("license_plate", "")
        if plate:
            plate_counts[plate] = plate_counts.get(plate, 0) + 1

    repeat_counts_by_track: dict[int, int] = {}
    new_events: list[dict[str, Any]] = []
    for row in rows:
        plate = str(row.get("license_plate", ""))
        track_id = int(row["track_id"])
        if plate:
            plate_counts[plate] = plate_counts.get(plate, 0) + 1
            repeat_count = plate_counts[plate]
        else:
            repeat_count = 0
        repeat_counts_by_track[track_id] = repeat_count

        event_id = f"{video_path.stem}_track_{track_id:04d}"
        identity = existing_identities.get(plate, {})
        driver_label = row.get("driver_label") or identity.get("driver_label", "")
        new_events.append(
            {
                "event_id": event_id,
                "video_name": video_path.name,
                "track_id": track_id,
                "class_name": row.get("class_name", ""),
                "license_plate": plate,
                "license_plate_source": row.get("license_plate_source", ""),
                "driver_label": driver_label,
                "start_seconds": row.get("start_seconds", ""),
                "end_seconds": row.get("end_seconds", ""),
                "visible_seconds": row.get("visible_seconds", ""),
                "avg_confidence": row.get("avg_confidence", ""),
                "primary_zone": row.get("primary_zone", ""),
                "movement_estimate": row.get("movement_estimate", ""),
                "repeated_event_count": repeat_count,
                "snapshot_path": row.get("snapshot_path", ""),
                "clip_path": row.get("clip_path", ""),
            }
        )

        if plate:
            existing = existing_identities.get(plate, {})
            existing_identities[plate] = {
                "license_plate": plate,
                "driver_label": driver_label,
                "event_count": plate_counts[plate],
                "first_video": existing.get("first_video") or video_path.name,
                "last_video": video_path.name,
                "last_snapshot_path": row.get("snapshot_path", ""),
                "notes": existing.get("notes", ""),
            }

    write_csv_dicts(event_log_path, existing_events + new_events, EVENT_COLUMNS)
    write_csv_dicts(identity_db_path, list(existing_identities.values()), IDENTITY_COLUMNS)
    return repeat_counts_by_track
