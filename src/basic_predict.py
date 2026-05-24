from __future__ import annotations

import argparse
import os
from pathlib import Path


DEFAULT_VEHICLE_CLASS_IDS = [2, 3, 5, 7]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a basic pretrained YOLO vehicle prediction pass on a video."
    )
    parser.add_argument("--video", default="videos/test_dashcam.mp4", help="Input video path.")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model path or name.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for YOLO prediction output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        print(f"Input video not found: {video_path}")
        print("Place a dashcam video at videos/test_dashcam.mp4 or pass --video.")
        return 1

    config_dir = Path("Ultralytics")
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir.resolve()))

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Missing dependency: ultralytics")
        print("Install project dependencies with: pip install -r requirements.txt")
        return 1

    print(f"Loading YOLO model: {args.model}")
    model = YOLO(args.model)

    print(f"Running prediction on {video_path}")
    model.predict(
        source=str(video_path),
        conf=args.conf,
        classes=DEFAULT_VEHICLE_CLASS_IDS,
        save=True,
        project=str(output_dir),
        name="basic_predict",
        exist_ok=True,
    )

    print(f"Prediction output saved under: {output_dir / 'basic_predict'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
