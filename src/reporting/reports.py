from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd

from database.store import connect, read_table


def vehicle_summary_dataframe(db_path: Path) -> pd.DataFrame:
    connection = connect(db_path)
    rows = read_table(
        connection,
        """
        SELECT
            vt.global_vehicle_id,
            COUNT(*) AS total_sightings,
            ROUND(SUM(vt.visible_seconds), 3) AS total_visible_seconds,
            ROUND(AVG(vt.avg_confidence), 4) AS average_confidence,
            ROUND(AVG(vt.similarity_score), 4) AS average_similarity,
            MIN(v.name) AS first_video,
            MAX(v.name) AS last_video,
            gv.representative_snapshot_path
        FROM vehicle_tracks vt
        JOIN videos v ON v.video_id = vt.video_id
        JOIN global_vehicles gv ON gv.global_vehicle_id = vt.global_vehicle_id
        GROUP BY vt.global_vehicle_id
        ORDER BY total_sightings DESC, total_visible_seconds DESC
        """,
    )
    connection.close()
    return pd.DataFrame(rows)


def timeline_dataframe(db_path: Path) -> pd.DataFrame:
    connection = connect(db_path)
    rows = read_table(
        connection,
        """
        SELECT
            vt.global_vehicle_id,
            v.name AS video_name,
            vt.local_track_id,
            vt.start_seconds,
            vt.end_seconds,
            vt.visible_seconds,
            vt.avg_confidence,
            vt.primary_zone,
            vt.movement_estimate,
            vt.similarity_score,
            vt.review_score,
            vt.review_priority,
            vt.snapshot_path,
            vt.clip_path
        FROM vehicle_tracks vt
        JOIN videos v ON v.video_id = vt.video_id
        ORDER BY vt.global_vehicle_id, v.name, vt.start_seconds
        """,
    )
    connection.close()
    return pd.DataFrame(rows)


def export_reports(db_path: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = vehicle_summary_dataframe(db_path)
    timeline = timeline_dataframe(db_path)

    summary_csv = output_dir / "persistent_vehicle_summary.csv"
    timeline_csv = output_dir / "persistent_vehicle_timeline.csv"
    html_path = output_dir / "persistent_vehicle_report.html"

    summaries.to_csv(summary_csv, index=False)
    timeline.to_csv(timeline_csv, index=False)

    summary_rows = []
    for row in summaries.to_dict(orient="records"):
        image = ""
        snapshot = str(row.get("representative_snapshot_path", ""))
        if snapshot:
            image = f'<img src="{escape(snapshot)}" style="max-width:180px;max-height:120px">'
        summary_rows.append(
            "<tr>"
            f"<td>{escape(str(row.get('global_vehicle_id', '')))}</td>"
            f"<td>{row.get('total_sightings', '')}</td>"
            f"<td>{row.get('total_visible_seconds', '')}</td>"
            f"<td>{row.get('average_confidence', '')}</td>"
            f"<td>{row.get('average_similarity', '')}</td>"
            f"<td>{image}</td>"
            "</tr>"
        )

    timeline_rows = []
    for row in timeline.to_dict(orient="records"):
        timeline_rows.append(
            "<tr>"
            f"<td>{escape(str(row.get('global_vehicle_id', '')))}</td>"
            f"<td>{escape(str(row.get('video_name', '')))}</td>"
            f"<td>{row.get('start_seconds', '')}</td>"
            f"<td>{row.get('visible_seconds', '')}</td>"
            f"<td>{escape(str(row.get('primary_zone', '')))}</td>"
            f"<td>{escape(str(row.get('movement_estimate', '')))}</td>"
            f"<td>{row.get('similarity_score', '')}</td>"
            f"<td>{row.get('review_score', '')}</td>"
            f"<td>{escape(str(row.get('snapshot_path', '')))}</td>"
            "</tr>"
        )

    html_path.write_text(
        """
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8">
          <title>Persistent Vehicle Report</title>
          <style>
            body { font-family: Arial, sans-serif; margin: 24px; color: #222; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 32px; }
            th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; font-size: 13px; }
            th { background: #f2f2f2; }
          </style>
        </head>
        <body>
          <h1>Persistent Vehicle Report</h1>
          <h2>Vehicle Summary</h2>
          <table>
            <tr><th>Vehicle ID</th><th>Sightings</th><th>Visible Seconds</th><th>Avg Confidence</th><th>Avg Similarity</th><th>Snapshot</th></tr>
        """
        + "\n".join(summary_rows)
        + """
          </table>
          <h2>Timeline</h2>
          <table>
            <tr><th>Vehicle ID</th><th>Video</th><th>Start Seconds</th><th>Visible Seconds</th><th>Zone</th><th>Movement</th><th>Similarity</th><th>Review Score</th><th>Snapshot</th></tr>
        """
        + "\n".join(timeline_rows)
        + """
          </table>
        </body>
        </html>
        """,
        encoding="utf-8",
    )
    return {"summary_csv": summary_csv, "timeline_csv": timeline_csv, "html": html_path}
