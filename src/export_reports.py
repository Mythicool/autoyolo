from __future__ import annotations

import argparse
from pathlib import Path

from config_loader import load_config
from reporting.reports import export_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export persistent vehicle reports.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))
    db_path = Path(args.db_path or config.get("database", {}).get("path", "data/vehicle_tracking.db"))
    output_dir = Path(args.output_dir or config.get("reports", {}).get("output_dir", "outputs/reports"))
    paths = export_reports(db_path, output_dir)
    print(f"Summary CSV: {paths['summary_csv']}")
    print(f"Timeline CSV: {paths['timeline_csv']}")
    print(f"HTML report: {paths['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
