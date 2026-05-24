from __future__ import annotations

from pathlib import Path
import shutil

import pandas as pd
import streamlit as st

from config_loader import load_config
from database.store import connect, merge_global_vehicle, read_table, reject_match


st.set_page_config(page_title="Dashcam Vehicle Review Dashboard", layout="wide")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path).fillna("")


def existing_file_from_cell(value: object, allowed_suffixes: set[str]) -> Path | None:
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_file() or path.suffix.lower() not in allowed_suffixes:
        return None
    return path


def resolve_paths(run_root: Path) -> dict[str, Path]:
    if (run_root / "logs").exists():
        return {
            "summary": run_root / "logs" / "vehicle_track_summary.csv",
            "review": run_root / "logs" / "review_candidates.csv",
            "snapshots": run_root / "snapshots" / "best",
            "clips": run_root / "clips",
            "events": run_root / "evidence" / "vehicle_events.csv",
            "identities": run_root / "evidence" / "vehicle_identity_db.csv",
        }

    return {
        "summary": run_root / "logs" / "vehicle_track_summary.csv",
        "review": run_root / "logs" / "review_candidates.csv",
        "snapshots": run_root / "snapshots" / "best",
        "clips": run_root / "outputs" / "clips",
        "events": run_root / "outputs" / "evidence" / "vehicle_events.csv",
        "identities": run_root / "outputs" / "evidence" / "vehicle_identity_db.csv",
    }


def dataframe_from_query(db_path: Path, query: str, params: tuple = ()) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    connection = connect(db_path)
    try:
        return pd.DataFrame(read_table(connection, query, params)).fillna("")
    finally:
        connection.close()


def options_for(dataframe: pd.DataFrame, column: str) -> list[str]:
    if column not in dataframe.columns or dataframe.empty:
        return []
    return sorted(str(value) for value in dataframe[column].dropna().unique() if str(value))


def filtered_tracks(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe

    filtered = dataframe.copy()
    left, middle, right = st.columns(3)
    with left:
        classes = st.multiselect("Class", options_for(filtered, "class_name"))
        zones = st.multiselect("Zone", options_for(filtered, "primary_zone"))
    with middle:
        movements = st.multiselect("Movement", options_for(filtered, "movement_estimate"))
        priorities = st.multiselect("Priority", options_for(filtered, "review_priority"))
    with right:
        min_visible = st.number_input("Min visible seconds", min_value=0.0, value=0.0, step=1.0)
        min_similarity = st.number_input("Min similarity", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    if classes:
        filtered = filtered[filtered["class_name"].astype(str).isin(classes)]
    if zones:
        filtered = filtered[filtered["primary_zone"].astype(str).isin(zones)]
    if movements:
        filtered = filtered[filtered["movement_estimate"].astype(str).isin(movements)]
    if priorities:
        filtered = filtered[filtered["review_priority"].astype(str).isin(priorities)]
    if "visible_seconds" in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered["visible_seconds"], errors="coerce").fillna(0) >= min_visible]
    if "similarity_score" in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered["similarity_score"], errors="coerce").fillna(0) >= min_similarity]
    return filtered


def show_image(path_value: object, caption: str = "") -> None:
    path = existing_file_from_cell(path_value, {".jpg", ".jpeg", ".png"})
    if path is None:
        st.caption("No image")
        return
    st.image(str(path), caption=caption or path.name, width="stretch")


def show_video(path_value: object) -> None:
    path = existing_file_from_cell(path_value, {".mp4", ".mov", ".avi", ".mkv", ".m4v"})
    if path is not None:
        st.video(str(path))


def load_track_table(db_path: Path) -> pd.DataFrame:
    return dataframe_from_query(
        db_path,
        """
        SELECT
            vt.track_pk,
            vt.global_vehicle_id,
            v.name AS video_name,
            vt.local_track_id,
            vt.class_name,
            vt.start_seconds,
            vt.end_seconds,
            vt.visible_seconds,
            vt.avg_confidence,
            vt.primary_zone,
            vt.movement_estimate,
            vt.similarity_score,
            vt.match_status,
            vt.review_score,
            vt.review_priority,
            vt.snapshot_path,
            vt.clip_path
        FROM vehicle_tracks vt
        JOIN videos v ON v.video_id = vt.video_id
        ORDER BY vt.review_score DESC, vt.start_seconds
        """,
    )


def load_vehicle_summary(db_path: Path) -> pd.DataFrame:
    return dataframe_from_query(
        db_path,
        """
        SELECT
            vt.global_vehicle_id,
            COUNT(*) AS total_sightings,
            ROUND(SUM(vt.visible_seconds), 3) AS total_visible_seconds,
            ROUND(AVG(vt.avg_confidence), 4) AS average_confidence,
            ROUND(AVG(vt.similarity_score), 4) AS average_similarity,
            vt.class_name,
            (
              SELECT primary_zone FROM vehicle_tracks zone_track
              WHERE zone_track.global_vehicle_id = vt.global_vehicle_id
              GROUP BY primary_zone ORDER BY COUNT(*) DESC LIMIT 1
            ) AS most_common_zone,
            (
              SELECT movement_estimate FROM vehicle_tracks move_track
              WHERE move_track.global_vehicle_id = vt.global_vehicle_id
              GROUP BY movement_estimate ORDER BY COUNT(*) DESC LIMIT 1
            ) AS most_common_movement,
            MIN(v.name) AS first_seen_video,
            MAX(v.name) AS last_seen_video,
            gv.representative_snapshot_path
        FROM vehicle_tracks vt
        JOIN videos v ON v.video_id = vt.video_id
        JOIN global_vehicles gv ON gv.global_vehicle_id = vt.global_vehicle_id
        GROUP BY vt.global_vehicle_id
        ORDER BY total_sightings DESC, total_visible_seconds DESC
        """,
    )


def track_browser(db_path: Path, page_size: int) -> None:
    tracks = load_track_table(db_path)
    if tracks.empty:
        st.info("No correlated tracks are in the database yet. Run `python src/correlate.py` or process a video.")
        return

    filtered = filtered_tracks(tracks)
    page_count = max(1, (len(filtered) + page_size - 1) // page_size)
    page = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1)
    start = (int(page) - 1) * page_size
    page_df = filtered.iloc[start : start + page_size]

    st.dataframe(page_df.drop(columns=["snapshot_path", "clip_path"], errors="ignore"), width="stretch", hide_index=True)
    st.subheader("Snapshots")
    columns = st.columns(4)
    for index, row in enumerate(page_df.to_dict(orient="records")):
        with columns[index % 4]:
            show_image(row.get("snapshot_path"), f"{row.get('global_vehicle_id')} | track {row.get('local_track_id')}")
            show_video(row.get("clip_path"))


def persistent_vehicle_browser(db_path: Path) -> None:
    vehicles = load_vehicle_summary(db_path)
    if vehicles.empty:
        st.info("No persistent vehicles found.")
        return

    st.dataframe(vehicles.drop(columns=["representative_snapshot_path"], errors="ignore"), width="stretch", hide_index=True)
    selected = st.selectbox("Vehicle ID", options=vehicles["global_vehicle_id"].astype(str).tolist())
    selected_row = vehicles[vehicles["global_vehicle_id"].astype(str) == selected].iloc[0].to_dict()
    left, right = st.columns([1, 2])
    with left:
        show_image(selected_row.get("representative_snapshot_path"), selected)
    with right:
        timeline = dataframe_from_query(
            db_path,
            """
            SELECT v.name AS video_name, vt.local_track_id, vt.start_seconds, vt.end_seconds,
                   vt.visible_seconds, vt.avg_confidence, vt.primary_zone, vt.movement_estimate,
                   vt.similarity_score, vt.review_score, vt.review_priority, vt.snapshot_path, vt.clip_path
            FROM vehicle_tracks vt
            JOIN videos v ON v.video_id = vt.video_id
            WHERE vt.global_vehicle_id = ?
            ORDER BY v.name, vt.start_seconds
            """,
            (selected,),
        )
        st.dataframe(timeline.drop(columns=["snapshot_path", "clip_path"], errors="ignore"), width="stretch", hide_index=True)


def similarity_review(db_path: Path) -> None:
    matches = dataframe_from_query(
        db_path,
        """
        SELECT
            sm.match_id,
            sm.status,
            sm.similarity_score,
            vt.track_pk,
            vt.global_vehicle_id AS query_global_vehicle_id,
            vt.local_track_id,
            vt.snapshot_path AS query_snapshot_path,
            sm.candidate_global_vehicle_id,
            gv.representative_snapshot_path AS candidate_snapshot_path,
            v.name AS video_name
        FROM similarity_matches sm
        JOIN vehicle_tracks vt ON vt.track_pk = sm.query_track_pk
        JOIN videos v ON v.video_id = vt.video_id
        LEFT JOIN global_vehicles gv ON gv.global_vehicle_id = sm.candidate_global_vehicle_id
        WHERE sm.status != 'rejected'
        ORDER BY sm.similarity_score DESC
        LIMIT 200
        """,
    )
    if matches.empty:
        st.info("No similarity candidates found.")
        return

    min_score = st.slider("Minimum similarity", 0.0, 1.0, 0.70, 0.01)
    matches = matches[pd.to_numeric(matches["similarity_score"], errors="coerce").fillna(0) >= min_score]
    st.dataframe(
        matches.drop(columns=["query_snapshot_path", "candidate_snapshot_path"], errors="ignore"),
        width="stretch",
        hide_index=True,
    )

    if matches.empty:
        return
    selected_match = st.selectbox("Review match", matches["match_id"].astype(str).tolist())
    row = matches[matches["match_id"].astype(str) == selected_match].iloc[0].to_dict()
    left, right = st.columns(2)
    with left:
        st.caption(f"Query: {row.get('query_global_vehicle_id')} track {row.get('local_track_id')}")
        show_image(row.get("query_snapshot_path"))
    with right:
        st.caption(f"Candidate: {row.get('candidate_global_vehicle_id')} score {row.get('similarity_score')}")
        show_image(row.get("candidate_snapshot_path"))

    action_left, action_right = st.columns(2)
    with action_left:
        if st.button("Merge as same vehicle"):
            connection = connect(db_path)
            try:
                merge_global_vehicle(
                    connection,
                    str(row["query_global_vehicle_id"]),
                    str(row["candidate_global_vehicle_id"]),
                )
            finally:
                connection.close()
            st.success("Vehicles merged. Refreshing data.")
            st.rerun()
    with action_right:
        if st.button("Reject this match"):
            connection = connect(db_path)
            try:
                reject_match(connection, int(row["match_id"]))
            finally:
                connection.close()
            st.success("Match rejected.")
            st.rerun()


def timeline_view(db_path: Path) -> None:
    timeline = dataframe_from_query(
        db_path,
        """
        SELECT vt.global_vehicle_id, v.name AS video_name, vt.local_track_id, vt.start_seconds,
               vt.end_seconds, vt.visible_seconds, vt.avg_confidence, vt.primary_zone,
               vt.movement_estimate, vt.similarity_score, vt.review_score, vt.review_priority,
               vt.snapshot_path, vt.clip_path
        FROM vehicle_tracks vt
        JOIN videos v ON v.video_id = vt.video_id
        ORDER BY vt.global_vehicle_id, v.name, vt.start_seconds
        """,
    )
    if timeline.empty:
        st.info("No timeline data found.")
        return

    selected = st.multiselect("Vehicle IDs", options_for(timeline, "global_vehicle_id"))
    if selected:
        timeline = timeline[timeline["global_vehicle_id"].astype(str).isin(selected)]
    st.dataframe(timeline.drop(columns=["snapshot_path", "clip_path"], errors="ignore"), width="stretch", hide_index=True)


def csv_fallback(run_root: Path) -> None:
    paths = resolve_paths(run_root)
    summary = read_csv(paths["summary"])
    review = read_csv(paths["review"])
    events = read_csv(paths["events"])
    identities = read_csv(paths["identities"])

    source = st.radio("CSV table", ["Review candidates", "All tracks"], horizontal=True)
    active = review if source == "Review candidates" else summary
    st.dataframe(filtered_tracks(active), width="stretch", hide_index=True)
    with st.expander("Evidence events"):
        st.dataframe(events, width="stretch", hide_index=True)
    with st.expander("Identity database"):
        st.dataframe(identities, width="stretch", hide_index=True)


def live_ops_view(db_path: Path) -> None:
    st.subheader("Live Operations")
    if st.checkbox("Auto refresh", value=True):
        st.caption("Refresh the browser tab or use Streamlit rerun controls for immediate updates.")

    sessions = dataframe_from_query(
        db_path,
        """
        SELECT session_id, started_at, ended_at, profile, status, config_path
        FROM live_sessions
        ORDER BY session_id DESC
        LIMIT 10
        """,
    )
    cameras = dataframe_from_query(
        db_path,
        """
        SELECT camera_id, friendly_name, source, status, last_frame_at, last_error,
               reconnect_attempts, frames_read, frames_processed, dropped_frames,
               current_fps, latency_ms, updated_at
        FROM camera_states
        ORDER BY camera_id
        """,
    )
    events = dataframe_from_query(
        db_path,
        """
        SELECT event_id, created_at, camera_id, event_type, severity, local_track_id,
               global_vehicle_id, class_name, zone, movement_estimate, review_score,
               similarity_score, confidence, visible_seconds, description, snapshot_path, clip_path
        FROM live_events
        ORDER BY event_id DESC
        LIMIT 200
        """,
    )
    metrics = dataframe_from_query(
        db_path,
        """
        SELECT camera_id, metric_name, ROUND(AVG(metric_value), 2) AS avg_value,
               ROUND(MAX(metric_value), 2) AS max_value, COUNT(*) AS samples
        FROM runtime_metrics
        WHERE created_at >= datetime('now', '-15 minutes')
        GROUP BY camera_id, metric_name
        ORDER BY camera_id, metric_name
        """,
    )

    top_left, top_right = st.columns(2)
    with top_left:
        st.markdown("**Sessions**")
        st.dataframe(sessions, width="stretch", hide_index=True)
    with top_right:
        st.markdown("**Storage**")
        for path_text in ["recordings", "outputs/live", "data"]:
            path = Path(path_text)
            if path.exists():
                usage = shutil.disk_usage(path.resolve().anchor or ".")
                size_mb = sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / (1024 * 1024)
                st.metric(path_text, f"{size_mb:.1f} MB", f"{usage.free / (1024 ** 3):.1f} GB free")

    st.markdown("**Camera Health**")
    st.dataframe(cameras, width="stretch", hide_index=True)
    st.markdown("**Recent Runtime Metrics**")
    st.dataframe(metrics, width="stretch", hide_index=True)
    st.markdown("**Live Event Feed**")
    st.dataframe(events.drop(columns=["snapshot_path", "clip_path"], errors="ignore"), width="stretch", hide_index=True)

    if not events.empty:
        selected = st.selectbox("Live event detail", events["event_id"].astype(str).tolist())
        event = events[events["event_id"].astype(str) == selected].iloc[0].to_dict()
        left, right = st.columns(2)
        with left:
            show_image(event.get("snapshot_path"), f"Event {event.get('event_id')}")
        with right:
            show_video(event.get("clip_path"))


def main() -> None:
    config = load_config(Path("config.json"))
    db_path = Path(config.get("database", {}).get("path", "data/vehicle_tracking.db"))
    page_size = int(config.get("dashboard", {}).get("page_size", 25))

    st.title("Dashcam Vehicle Review")
    st.caption(f"SQLite database: {db_path}")
    run_root = Path(st.sidebar.text_input("Run folder for CSV fallback", value=".")).expanduser()
    db_override = st.sidebar.text_input("Database path", value=str(db_path))
    db_path = Path(db_override)

    tab_live, tab_tracks, tab_vehicles, tab_similarity, tab_timeline, tab_csv = st.tabs(
        ["Live Ops", "Track Review", "Persistent Vehicles", "Similarity Review", "Timeline", "CSV Fallback"]
    )
    with tab_live:
        live_ops_view(db_path)
    with tab_tracks:
        track_browser(db_path, page_size)
    with tab_vehicles:
        persistent_vehicle_browser(db_path)
    with tab_similarity:
        similarity_review(db_path)
    with tab_timeline:
        timeline_view(db_path)
    with tab_csv:
        csv_fallback(run_root)


if __name__ == "__main__":
    main()
