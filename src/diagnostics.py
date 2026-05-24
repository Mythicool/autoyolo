from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show local hardware and inference diagnostics.")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def resolve_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "0" if torch.cuda.is_available() else "cpu"


def main() -> int:
    args = parse_args()
    Path("Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("Ultralytics").resolve()))
    print("Dashcam monitor diagnostics")
    print(f"Workspace: {Path.cwd()}")

    try:
        import cv2
        print(f"OpenCV: {cv2.__version__}")
    except Exception as exc:
        print(f"OpenCV unavailable: {exc}")

    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            index = torch.cuda.current_device()
            print(f"GPU: {torch.cuda.get_device_name(index)}")
            props = torch.cuda.get_device_properties(index)
            print(f"GPU memory: {props.total_memory / (1024 ** 3):.2f} GB")
    except Exception as exc:
        print(f"PyTorch unavailable: {exc}")

    try:
        import numpy as np
        from ultralytics import YOLO

        device = resolve_device(args.device)
        model = YOLO(args.model)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        warmup = model.predict(source=frame, imgsz=args.imgsz, device=device, verbose=False)
        del warmup
        started = time.perf_counter()
        runs = 5
        for _ in range(runs):
            model.predict(source=frame, imgsz=args.imgsz, device=device, verbose=False)
        avg_ms = ((time.perf_counter() - started) / runs) * 1000
        print(f"Inference device: {device}")
        print(f"Average blank-frame inference: {avg_ms:.1f} ms")
        if avg_ms < 80:
            print("Recommended profile: high_accuracy or balanced")
        elif avg_ms < 180:
            print("Recommended profile: balanced")
        else:
            print("Recommended profile: low_power")
    except Exception as exc:
        print(f"Inference benchmark failed: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
