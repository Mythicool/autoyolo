from __future__ import annotations

import argparse
from argparse import Namespace
from pathlib import Path

from main import run_tracking


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process every dashcam video in a folder.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--tracker", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-snapshots", action="store_true", default=True)
    parser.add_argument("--no-snapshots", dest="save_snapshots", action="store_false")
    parser.add_argument("--save-clips", action="store_true")
    return parser.parse_args()


def find_videos(videos_dir: Path) -> list[Path]:
    if not videos_dir.exists():
        return []
    return sorted(path for path in videos_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)


def output_folder_has_results(output_dir: Path) -> bool:
    return output_dir.exists() and any(output_dir.iterdir())


def build_tracking_args(args: argparse.Namespace, video_path: Path, output_dir: Path) -> Namespace:
    return Namespace(
        config=args.config,
        video=str(video_path),
        model=args.model,
        tracker=args.tracker,
        conf=args.conf,
        output_dir=str(output_dir),
        output_video=None,
        tracks_csv=None,
        summary_csv=None,
        review_csv=None,
        snapshots_dir=None,
        clips_dir=None,
        evidence_dir=None,
        review_min_seconds=None,
        review_min_confidence=None,
        clip_pre_roll=None,
        clip_post_roll=None,
        save_snapshots=args.save_snapshots,
        save_clips=args.save_clips,
        dashboard=False,
        imgsz=args.imgsz,
        device=args.device,
        show=False,
    )


def main() -> int:
    args = parse_args()
    videos_dir = Path(args.videos_dir)
    output_root = Path(args.output_root)
    videos = find_videos(videos_dir)

    if not videos:
        print(f"No videos found in {videos_dir}")
        return 1

    failures = 0
    for video_path in videos:
        output_dir = output_root / video_path.stem
        if output_folder_has_results(output_dir) and not args.overwrite:
            print(f"Skipping {video_path.name}: {output_dir} already exists. Use --overwrite to rerun.")
            continue

        print(f"Processing {video_path.name} -> {output_dir}")
        tracking_args = build_tracking_args(args, video_path, output_dir)
        exit_code = run_tracking(tracking_args)
        if exit_code != 0:
            failures += 1
            print(f"Failed: {video_path.name}")

    if failures:
        print(f"Batch complete with {failures} failure(s).")
        return 1
    print("Batch complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
