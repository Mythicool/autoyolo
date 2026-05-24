from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw a polygon zone on a camera frame and save it to live config.")
    parser.add_argument("--config", default="config/live_config.yaml")
    parser.add_argument("--camera-id", default="camera_front")
    parser.add_argument("--zone-name", default="custom_zone")
    parser.add_argument("--source", default=None, help="Override source for preview frame.")
    return parser.parse_args()


def source_for_opencv(source: str):
    return int(source) if str(source).isdigit() else source


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        return 1

    config = json.loads(config_path.read_text(encoding="utf-8"))
    camera = next((item for item in config.get("cameras", []) if item.get("camera_id") == args.camera_id), None)
    if camera is None:
        print(f"Camera not found in config: {args.camera_id}")
        return 1

    source = args.source or camera.get("source")
    try:
        import cv2
    except ImportError:
        print("OpenCV is required for the zone editor.")
        return 1

    capture = cv2.VideoCapture(source_for_opencv(str(source)))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        print(f"Could not read a preview frame from: {source}")
        return 1

    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    window_name = "Zone editor - click polygon points, Enter to save, Esc to cancel"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        preview = frame.copy()
        for point in points:
            cv2.circle(preview, point, 5, (0, 255, 0), -1)
        if len(points) >= 2:
            for index in range(len(points) - 1):
                cv2.line(preview, points[index], points[index + 1], (0, 255, 0), 2)
        if len(points) >= 3:
            cv2.line(preview, points[-1], points[0], (0, 255, 0), 2)
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10):
            break
        if key == 27:
            cv2.destroyAllWindows()
            print("Canceled.")
            return 1

    cv2.destroyAllWindows()
    if len(points) < 3:
        print("Need at least 3 points for a polygon.")
        return 1

    height, width = frame.shape[:2]
    normalized_points = [[round(x / width, 4), round(y / height, 4)] for x, y in points]
    zones = camera.setdefault("zones", [])
    zones = [zone for zone in zones if zone.get("name") != args.zone_name]
    zones.append(
        {
            "name": args.zone_name,
            "type": "polygon",
            "normalized": True,
            "points": normalized_points,
        }
    )
    camera["zones"] = zones
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved zone {args.zone_name} to {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
