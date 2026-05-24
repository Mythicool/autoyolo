from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config_loader import load_config
from reid.embeddings import get_or_create_embedding


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild local vehicle snapshot embeddings.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--summary-csv", default="logs/vehicle_track_summary.csv")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))
    reid_config = config.get("reid", {})
    cache_dir = Path(reid_config.get("embedding_cache_dir", "data/embeddings"))
    model_name = str(reid_config.get("embedding_model", "opencv_color_texture_v1"))
    summary_csv = Path(args.summary_csv)
    if not summary_csv.exists():
        print(f"Summary CSV not found: {summary_csv}")
        return 1

    dataframe = pd.read_csv(summary_csv).fillna("")
    rebuilt = 0
    skipped = 0
    for value in dataframe.get("snapshot_path", []):
        snapshot_path = Path(str(value).strip())
        if not snapshot_path.is_file():
            skipped += 1
            continue
        if args.force:
            cache_path = cache_dir / model_name
            for candidate in cache_path.glob("*.npy"):
                candidate.unlink(missing_ok=True)
            args.force = False
        get_or_create_embedding(snapshot_path, cache_dir, model_name)
        rebuilt += 1

    print(f"Embeddings ready: {rebuilt}; skipped missing snapshots: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
