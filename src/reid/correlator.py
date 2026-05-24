from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from database.store import (
    connect,
    create_global_vehicle,
    delete_tracks_for_video,
    insert_similarity_matches,
    insert_track,
    list_global_representatives,
    upsert_video,
    vehicle_sighting_counts,
)
from reid.embeddings import cosine_similarity, get_or_create_embedding, load_embedding


DEFAULT_REVIEW_WEIGHTS = {
    "visible_duration": 0.25,
    "confidence": 0.20,
    "centeredness": 0.15,
    "box_size": 0.15,
    "repeated_frequency": 0.15,
    "zone_persistence": 0.10,
}


def priority_for_score(score: float) -> str:
    if score >= 70:
        return "HIGH"
    if score >= 40:
        return "MEDIUM"
    return "LOW"


def weighted_review_score(row: dict[str, Any], sighting_count: int, weights: dict[str, float]) -> tuple[float, str]:
    visible = float(row.get("visible_seconds", 0) or 0)
    confidence = float(row.get("avg_confidence", 0) or 0)
    centeredness = float(row.get("avg_centeredness", 0) or 0)
    box_ratio = float(row.get("avg_box_area_ratio", 0) or 0)
    zone_persistence = float(row.get("zone_persistence", 0) or 0)

    components = {
        "visible_duration": min(1.0, visible / 10.0),
        "confidence": min(1.0, confidence),
        "centeredness": min(1.0, max(0.0, centeredness)),
        "box_size": min(1.0, box_ratio / 0.08),
        "repeated_frequency": min(1.0, max(0, sighting_count - 1) / 3.0),
        "zone_persistence": min(1.0, max(0.0, zone_persistence)),
    }
    total_weight = sum(float(weights.get(key, 0)) for key in components) or 1.0
    score = 100.0 * sum(components[key] * float(weights.get(key, 0)) for key in components) / total_weight
    score = round(score, 2)
    return score, priority_for_score(score)


def load_representatives(connection, embedding_model: str) -> list[dict[str, Any]]:
    representatives: list[dict[str, Any]] = []
    for row in list_global_representatives(connection):
        embedding_path = Path(row["representative_embedding_path"] or "")
        embedding = load_embedding(embedding_path) if embedding_path.is_file() else None
        if embedding is None:
            continue
        representatives.append(
            {
                "global_vehicle_id": row["global_vehicle_id"],
                "class_name": row["class_name"],
                "snapshot_path": row["representative_snapshot_path"],
                "embedding_path": str(embedding_path),
                "embedding": embedding,
            }
        )
    return representatives


def top_matches(
    embedding: np.ndarray,
    representatives: list[dict[str, Any]],
    class_name: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    matches = [
        {
            "candidate_global_vehicle_id": item["global_vehicle_id"],
            "candidate_track_pk": None,
            "similarity_score": round(cosine_similarity(embedding, item["embedding"]), 4),
            "status": "candidate",
        }
        for item in representatives
        if not class_name or not item.get("class_name") or item.get("class_name") == class_name
    ]
    return sorted(matches, key=lambda item: item["similarity_score"], reverse=True)[:limit]


def correlate_summary_csv(
    summary_csv: Path,
    review_csv: Path,
    video_path: Path,
    output_root: Path,
    db_path: Path,
    embedding_cache_dir: Path,
    embedding_model: str,
    similarity_threshold: float,
    review_min_seconds: float,
    review_min_confidence: float,
    review_weights: dict[str, float] | None = None,
) -> dict[str, int]:
    if not summary_csv.exists():
        return {"tracks": 0, "auto_matches": 0, "new_vehicles": 0, "skipped": 0}

    dataframe = pd.read_csv(summary_csv).fillna("")
    if dataframe.empty:
        return {"tracks": 0, "auto_matches": 0, "new_vehicles": 0, "skipped": 0}

    weights = {**DEFAULT_REVIEW_WEIGHTS, **(review_weights or {})}
    connection = connect(db_path)
    auto_matches = 0
    new_vehicles = 0
    skipped = 0

    with connection:
        video_id = upsert_video(connection, video_path, output_root, summary_csv, review_csv)
        delete_tracks_for_video(connection, video_id)
        representatives = load_representatives(connection, embedding_model)

        enriched_rows: list[dict[str, Any]] = []
        for raw_row in dataframe.to_dict(orient="records"):
            row = dict(raw_row)
            snapshot_path = Path(str(row.get("snapshot_path", "")).strip())
            if not snapshot_path.is_file():
                row.update(
                    {
                        "global_vehicle_id": "",
                        "similarity_score": 0.0,
                        "match_status": "missing_snapshot",
                        "embedding_path": "",
                        "embedding_model": embedding_model,
                    }
                )
                skipped += 1
                enriched_rows.append(row)
                continue

            try:
                embedding, cache_path, _cached = get_or_create_embedding(snapshot_path, embedding_cache_dir, embedding_model)
            except Exception as exc:
                row.update(
                    {
                        "global_vehicle_id": "",
                        "similarity_score": 0.0,
                        "match_status": f"embedding_error:{exc}",
                        "embedding_path": "",
                        "embedding_model": embedding_model,
                    }
                )
                skipped += 1
                enriched_rows.append(row)
                continue

            matches = top_matches(embedding, representatives, str(row.get("class_name", "")))
            best = matches[0] if matches else None
            if best and float(best["similarity_score"]) >= similarity_threshold:
                global_vehicle_id = str(best["candidate_global_vehicle_id"])
                similarity_score = float(best["similarity_score"])
                match_status = "auto_match"
                auto_matches += 1
            else:
                global_vehicle_id = create_global_vehicle(
                    connection,
                    str(row.get("class_name", "")),
                    str(snapshot_path),
                    str(cache_path),
                )
                similarity_score = float(best["similarity_score"]) if best else 0.0
                match_status = "new_vehicle"
                new_vehicles += 1

            row.update(
                {
                    "global_vehicle_id": global_vehicle_id,
                    "similarity_score": round(similarity_score, 4),
                    "match_status": match_status,
                    "embedding_path": str(cache_path),
                    "embedding_model": embedding_model,
                }
            )
            track_pk = insert_track(connection, video_id, row)
            insert_similarity_matches(connection, track_pk, matches)
            enriched_rows.append(row)

        counts = vehicle_sighting_counts(connection)
        for row in enriched_rows:
            global_vehicle_id = str(row.get("global_vehicle_id", ""))
            sighting_count = counts.get(global_vehicle_id, 0)
            row["repeated_event_count"] = max(0, sighting_count - 1)
            score, priority = weighted_review_score(row, sighting_count, weights)
            row["review_score"] = score
            row["review_priority"] = priority

    enriched = pd.DataFrame(enriched_rows)
    enriched.to_csv(summary_csv, index=False)
    review = enriched[
        (pd.to_numeric(enriched["visible_seconds"], errors="coerce").fillna(0) >= review_min_seconds)
        & (pd.to_numeric(enriched["avg_confidence"], errors="coerce").fillna(0) >= review_min_confidence)
    ]
    review.to_csv(review_csv, index=False)
    return {
        "tracks": len(enriched_rows),
        "auto_matches": auto_matches,
        "new_vehicles": new_vehicles,
        "skipped": skipped,
    }
