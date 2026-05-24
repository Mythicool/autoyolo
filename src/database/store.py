from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    initialize_schema(connection)
    return connection


def initialize_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS schema_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS videos (
            video_id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            processed_at TEXT NOT NULL,
            output_root TEXT,
            summary_csv TEXT,
            review_csv TEXT
        );

        CREATE TABLE IF NOT EXISTS global_vehicles (
            global_vehicle_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            class_name TEXT,
            representative_snapshot_path TEXT,
            representative_embedding_path TEXT,
            notes TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS vehicle_tracks (
            track_pk INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            local_track_id INTEGER NOT NULL,
            global_vehicle_id TEXT NOT NULL,
            class_name TEXT,
            first_frame INTEGER,
            last_frame INTEGER,
            start_seconds REAL,
            end_seconds REAL,
            visible_seconds REAL,
            frames_seen INTEGER,
            avg_confidence REAL,
            avg_box_area REAL,
            avg_box_area_ratio REAL,
            avg_centeredness REAL,
            primary_zone TEXT,
            zones_seen TEXT,
            zone_changes INTEGER,
            zone_persistence REAL,
            movement_estimate TEXT,
            license_plate TEXT,
            license_plate_source TEXT,
            driver_label TEXT,
            repeated_event_count INTEGER DEFAULT 0,
            snapshot_path TEXT,
            clip_path TEXT,
            embedding_path TEXT,
            embedding_model TEXT,
            similarity_score REAL,
            match_status TEXT,
            review_score REAL,
            review_priority TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE,
            FOREIGN KEY(global_vehicle_id) REFERENCES global_vehicles(global_vehicle_id)
        );

        CREATE TABLE IF NOT EXISTS similarity_matches (
            match_id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_track_pk INTEGER,
            candidate_global_vehicle_id TEXT,
            candidate_track_pk INTEGER,
            similarity_score REAL NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(query_track_pk) REFERENCES vehicle_tracks(track_pk) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS review_decisions (
            decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_track_pk INTEGER,
            target_global_vehicle_id TEXT,
            decision TEXT NOT NULL,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS live_sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            config_path TEXT,
            profile TEXT,
            status TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS camera_states (
            camera_id TEXT PRIMARY KEY,
            session_id INTEGER,
            friendly_name TEXT,
            source TEXT,
            enabled INTEGER DEFAULT 1,
            status TEXT NOT NULL,
            last_frame_at TEXT,
            last_error TEXT,
            reconnect_attempts INTEGER DEFAULT 0,
            frames_read INTEGER DEFAULT 0,
            frames_processed INTEGER DEFAULT 0,
            dropped_frames INTEGER DEFAULT 0,
            current_fps REAL DEFAULT 0,
            latency_ms REAL DEFAULT 0,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS live_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            camera_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            local_track_id INTEGER,
            global_vehicle_id TEXT,
            class_name TEXT,
            zone TEXT,
            movement_estimate TEXT,
            review_score REAL DEFAULT 0,
            similarity_score REAL DEFAULT 0,
            confidence REAL DEFAULT 0,
            visible_seconds REAL DEFAULT 0,
            description TEXT,
            snapshot_path TEXT,
            clip_path TEXT,
            created_at TEXT NOT NULL,
            dedupe_key TEXT
        );

        CREATE TABLE IF NOT EXISTS runtime_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            camera_id TEXT,
            metric_name TEXT NOT NULL,
            metric_value REAL NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS stream_reconnects (
            reconnect_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            camera_id TEXT NOT NULL,
            source TEXT,
            reason TEXT,
            attempt INTEGER,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_live_events_created ON live_events(created_at);
        CREATE INDEX IF NOT EXISTS idx_runtime_metrics_created ON runtime_metrics(created_at);
        """
    )
    connection.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
        ("schema_version", str(SCHEMA_VERSION)),
    )
    ensure_column(connection, "live_events", "similarity_score", "REAL DEFAULT 0")
    connection.commit()


def ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def upsert_video(connection: sqlite3.Connection, video_path: Path, output_root: Path, summary_csv: Path, review_csv: Path) -> int:
    resolved = str(video_path)
    now = utc_now()
    connection.execute(
        """
        INSERT INTO videos(path, name, processed_at, output_root, summary_csv, review_csv)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            processed_at=excluded.processed_at,
            output_root=excluded.output_root,
            summary_csv=excluded.summary_csv,
            review_csv=excluded.review_csv
        """,
        (resolved, video_path.name, now, str(output_root), str(summary_csv), str(review_csv)),
    )
    row = connection.execute("SELECT video_id FROM videos WHERE path = ?", (resolved,)).fetchone()
    return int(row["video_id"])


def delete_tracks_for_video(connection: sqlite3.Connection, video_id: int) -> None:
    connection.execute("DELETE FROM vehicle_tracks WHERE video_id = ?", (video_id,))


def next_global_vehicle_id(connection: sqlite3.Connection) -> str:
    row = connection.execute("SELECT COUNT(*) AS count FROM global_vehicles").fetchone()
    return f"vehicle_global_{int(row['count']) + 1:04d}"


def create_global_vehicle(
    connection: sqlite3.Connection,
    class_name: str,
    snapshot_path: str,
    embedding_path: str,
) -> str:
    global_vehicle_id = next_global_vehicle_id(connection)
    now = utc_now()
    connection.execute(
        """
        INSERT INTO global_vehicles(
            global_vehicle_id, created_at, updated_at, class_name,
            representative_snapshot_path, representative_embedding_path
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (global_vehicle_id, now, now, class_name, snapshot_path, embedding_path),
    )
    return global_vehicle_id


def list_global_representatives(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    return connection.execute(
        """
        SELECT global_vehicle_id, class_name, representative_snapshot_path, representative_embedding_path
        FROM global_vehicles
        ORDER BY global_vehicle_id
        """
    ).fetchall()


def insert_track(connection: sqlite3.Connection, video_id: int, row: dict[str, Any]) -> int:
    now = utc_now()
    connection.execute(
        """
        INSERT INTO vehicle_tracks(
            video_id, local_track_id, global_vehicle_id, class_name, first_frame, last_frame,
            start_seconds, end_seconds, visible_seconds, frames_seen, avg_confidence,
            avg_box_area, avg_box_area_ratio, avg_centeredness, primary_zone, zones_seen,
            zone_changes, zone_persistence, movement_estimate, license_plate,
            license_plate_source, driver_label, repeated_event_count, snapshot_path,
            clip_path, embedding_path, embedding_model, similarity_score, match_status,
            review_score, review_priority, created_at
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            video_id,
            int(row.get("track_id", 0)),
            row.get("global_vehicle_id", ""),
            row.get("class_name", ""),
            int(row.get("first_frame", 0)),
            int(row.get("last_frame", 0)),
            float(row.get("start_seconds", 0) or 0),
            float(row.get("end_seconds", 0) or 0),
            float(row.get("visible_seconds", 0) or 0),
            int(row.get("frames_seen", 0) or 0),
            float(row.get("avg_confidence", 0) or 0),
            float(row.get("avg_box_area", 0) or 0),
            float(row.get("avg_box_area_ratio", 0) or 0),
            float(row.get("avg_centeredness", 0) or 0),
            row.get("primary_zone", ""),
            row.get("zones_seen", ""),
            int(row.get("zone_changes", 0) or 0),
            float(row.get("zone_persistence", 0) or 0),
            row.get("movement_estimate", ""),
            row.get("license_plate", ""),
            row.get("license_plate_source", ""),
            row.get("driver_label", ""),
            int(row.get("repeated_event_count", 0) or 0),
            row.get("snapshot_path", ""),
            row.get("clip_path", ""),
            row.get("embedding_path", ""),
            row.get("embedding_model", ""),
            float(row.get("similarity_score", 0) or 0),
            row.get("match_status", ""),
            float(row.get("review_score", 0) or 0),
            row.get("review_priority", ""),
            now,
        ),
    )
    return int(connection.execute("SELECT last_insert_rowid() AS id").fetchone()["id"])


def insert_similarity_matches(
    connection: sqlite3.Connection,
    query_track_pk: int,
    matches: list[dict[str, Any]],
) -> None:
    now = utc_now()
    for match in matches:
        connection.execute(
            """
            INSERT INTO similarity_matches(
                query_track_pk, candidate_global_vehicle_id, candidate_track_pk,
                similarity_score, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                query_track_pk,
                match.get("candidate_global_vehicle_id", ""),
                match.get("candidate_track_pk"),
                float(match.get("similarity_score", 0) or 0),
                match.get("status", "candidate"),
                now,
            ),
        )


def vehicle_sighting_counts(connection: sqlite3.Connection) -> dict[str, int]:
    rows = connection.execute(
        "SELECT global_vehicle_id, COUNT(*) AS count FROM vehicle_tracks GROUP BY global_vehicle_id"
    ).fetchall()
    return {row["global_vehicle_id"]: int(row["count"]) for row in rows}


def read_table(connection: sqlite3.Connection, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    return [dict(row) for row in connection.execute(query, params).fetchall()]


def merge_global_vehicle(connection: sqlite3.Connection, source_global_id: str, target_global_id: str) -> None:
    if source_global_id == target_global_id:
        return
    connection.execute(
        "UPDATE vehicle_tracks SET global_vehicle_id = ? WHERE global_vehicle_id = ?",
        (target_global_id, source_global_id),
    )
    connection.execute(
        "UPDATE similarity_matches SET candidate_global_vehicle_id = ? WHERE candidate_global_vehicle_id = ?",
        (target_global_id, source_global_id),
    )
    connection.execute("DELETE FROM global_vehicles WHERE global_vehicle_id = ?", (source_global_id,))
    connection.execute(
        "INSERT INTO review_decisions(target_global_vehicle_id, decision, notes, created_at) VALUES (?, ?, ?, ?)",
        (target_global_id, "merge", f"Merged {source_global_id} into {target_global_id}", utc_now()),
    )
    connection.commit()


def reject_match(connection: sqlite3.Connection, match_id: int, notes: str = "") -> None:
    connection.execute("UPDATE similarity_matches SET status = 'rejected' WHERE match_id = ?", (match_id,))
    connection.execute(
        "INSERT INTO review_decisions(decision, notes, created_at) VALUES (?, ?, ?)",
        ("reject", notes or f"Rejected match {match_id}", utc_now()),
    )
    connection.commit()


def export_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def start_live_session(connection: sqlite3.Connection, config_path: Path, profile: str) -> int:
    connection.execute(
        "INSERT INTO live_sessions(started_at, config_path, profile, status) VALUES (?, ?, ?, ?)",
        (utc_now(), str(config_path), profile, "running"),
    )
    connection.commit()
    return int(connection.execute("SELECT last_insert_rowid() AS id").fetchone()["id"])


def end_live_session(connection: sqlite3.Connection, session_id: int, status: str = "stopped") -> None:
    connection.execute(
        "UPDATE live_sessions SET ended_at = ?, status = ? WHERE session_id = ?",
        (utc_now(), status, session_id),
    )
    connection.commit()


def upsert_camera_state(connection: sqlite3.Connection, row: dict[str, Any]) -> None:
    existing = connection.execute(
        "SELECT * FROM camera_states WHERE camera_id = ?",
        (row.get("camera_id"),),
    ).fetchone()
    if existing is not None:
        merged = dict(existing)
        merged.update({key: value for key, value in row.items() if value is not None})
        row = merged
    connection.execute(
        """
        INSERT INTO camera_states(
            camera_id, session_id, friendly_name, source, enabled, status, last_frame_at,
            last_error, reconnect_attempts, frames_read, frames_processed, dropped_frames,
            current_fps, latency_ms, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(camera_id) DO UPDATE SET
            session_id=excluded.session_id,
            friendly_name=excluded.friendly_name,
            source=excluded.source,
            enabled=excluded.enabled,
            status=excluded.status,
            last_frame_at=excluded.last_frame_at,
            last_error=excluded.last_error,
            reconnect_attempts=excluded.reconnect_attempts,
            frames_read=excluded.frames_read,
            frames_processed=excluded.frames_processed,
            dropped_frames=excluded.dropped_frames,
            current_fps=excluded.current_fps,
            latency_ms=excluded.latency_ms,
            updated_at=excluded.updated_at
        """,
        (
            row.get("camera_id"),
            row.get("session_id"),
            row.get("friendly_name", ""),
            row.get("source", ""),
            int(row.get("enabled", 1)),
            row.get("status", "unknown"),
            row.get("last_frame_at", ""),
            row.get("last_error", ""),
            int(row.get("reconnect_attempts", 0)),
            int(row.get("frames_read", 0)),
            int(row.get("frames_processed", 0)),
            int(row.get("dropped_frames", 0)),
            float(row.get("current_fps", 0) or 0),
            float(row.get("latency_ms", 0) or 0),
            utc_now(),
        ),
    )


def insert_live_event(connection: sqlite3.Connection, row: dict[str, Any]) -> int:
    connection.execute(
        """
        INSERT INTO live_events(
            session_id, camera_id, event_type, severity, local_track_id, global_vehicle_id,
            class_name, zone, movement_estimate, review_score, similarity_score, confidence, visible_seconds,
            description, snapshot_path, clip_path, created_at, dedupe_key
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row.get("session_id"),
            row.get("camera_id"),
            row.get("event_type", ""),
            row.get("severity", "INFO"),
            row.get("local_track_id"),
            row.get("global_vehicle_id", ""),
            row.get("class_name", ""),
            row.get("zone", ""),
            row.get("movement_estimate", ""),
            float(row.get("review_score", 0) or 0),
            float(row.get("similarity_score", 0) or 0),
            float(row.get("confidence", 0) or 0),
            float(row.get("visible_seconds", 0) or 0),
            row.get("description", ""),
            row.get("snapshot_path", ""),
            row.get("clip_path", ""),
            row.get("created_at", utc_now()),
            row.get("dedupe_key", ""),
        ),
    )
    return int(connection.execute("SELECT last_insert_rowid() AS id").fetchone()["id"])


def insert_runtime_metric(
    connection: sqlite3.Connection,
    session_id: int,
    camera_id: str,
    metric_name: str,
    metric_value: float,
) -> None:
    connection.execute(
        "INSERT INTO runtime_metrics(session_id, camera_id, metric_name, metric_value, created_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, camera_id, metric_name, float(metric_value), utc_now()),
    )


def insert_reconnect(
    connection: sqlite3.Connection,
    session_id: int,
    camera_id: str,
    source: str,
    reason: str,
    attempt: int,
) -> None:
    connection.execute(
        "INSERT INTO stream_reconnects(session_id, camera_id, source, reason, attempt, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, camera_id, source, reason, attempt, utc_now()),
    )
