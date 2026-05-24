from __future__ import annotations

import argparse
from pathlib import Path

from config_loader import load_config
from reid.correlator import correlate_summary_csv
from reporting.reports import export_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Correlate tracked vehicle snapshots into persistent vehicle IDs.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--summary-csv", default="logs/vehicle_track_summary.csv")
    parser.add_argument("--review-csv", default="logs/review_candidates.csv")
    parser.add_argument("--video", default=None)
    parser.add_argument("--output-root", default=".")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--reset-db", action="store_true", help="Delete and rebuild the SQLite database before correlating.")
    parser.add_argument("--export-reports", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))
    reid_config = config.get("reid", {})
    if not reid_config.get("enabled", True):
        print("ReID is disabled in config.")
        return 0

    video_path = Path(args.video or config.get("video_path", "videos/test_dashcam.mp4"))
    db_path = Path(args.db_path or config.get("database", {}).get("path", "data/vehicle_tracking.db"))
    if args.reset_db and db_path.exists():
        db_path.unlink()
        print(f"Reset database: {db_path}")
    embedding_cache = Path(reid_config.get("embedding_cache_dir", "data/embeddings"))
    embedding_model = str(reid_config.get("embedding_model", "opencv_color_texture_v1"))
    threshold = args.threshold if args.threshold is not None else float(reid_config.get("similarity_threshold", 0.86))

    result = correlate_summary_csv(
        summary_csv=Path(args.summary_csv),
        review_csv=Path(args.review_csv),
        video_path=video_path,
        output_root=Path(args.output_root),
        db_path=db_path,
        embedding_cache_dir=embedding_cache,
        embedding_model=embedding_model,
        similarity_threshold=threshold,
        review_min_seconds=float(config.get("review_min_visible_seconds", 10.0)),
        review_min_confidence=float(config.get("review_min_confidence", 0.60)),
        review_weights=config.get("review_score_weights", {}),
    )
    print(
        "Correlation complete: "
        f"{result['tracks']} tracks, {result['auto_matches']} auto matches, "
        f"{result['new_vehicles']} new persistent vehicles, {result['skipped']} skipped"
    )

    if args.export_reports:
        paths = export_reports(db_path, Path(config.get("reports", {}).get("output_dir", "outputs/reports")))
        print(f"Reports: {paths['summary_csv']}, {paths['timeline_csv']}, {paths['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
