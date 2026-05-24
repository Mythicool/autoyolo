from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


EMBEDDING_VERSION = "opencv_color_texture_v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def embedding_cache_path(snapshot_path: Path, cache_dir: Path, model_name: str) -> Path:
    key = f"{model_name}:{EMBEDDING_VERSION}:{snapshot_path.resolve()}:{file_sha256(snapshot_path)}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return cache_dir / model_name / f"{digest}.npy"


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


def compute_opencv_embedding(snapshot_path: Path) -> np.ndarray:
    image = cv2.imread(str(snapshot_path))
    if image is None or image.size == 0:
        raise ValueError(f"Could not read snapshot for embedding: {snapshot_path}")

    image = cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hist_h = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

    grid_features: list[float] = []
    for y in range(0, 160, 40):
        for x in range(0, 160, 40):
            patch = image[y : y + 40, x : x + 40]
            patch_hsv = hsv[y : y + 40, x : x + 40]
            grid_features.extend(patch.mean(axis=(0, 1)).tolist())
            grid_features.extend(patch.std(axis=(0, 1)).tolist())
            grid_features.extend(patch_hsv.mean(axis=(0, 1)).tolist())

    edges = cv2.Canny(gray, 80, 160)
    edge_hist_x = edges.mean(axis=0).reshape(16, 10).mean(axis=1)
    edge_hist_y = edges.mean(axis=1).reshape(16, 10).mean(axis=1)

    vector = np.concatenate(
        [
            hist_h,
            hist_s,
            hist_v,
            np.asarray(grid_features, dtype=np.float32),
            edge_hist_x.astype(np.float32),
            edge_hist_y.astype(np.float32),
        ]
    ).astype(np.float32)
    return l2_normalize(vector)


def load_embedding(path: Path) -> np.ndarray | None:
    try:
        vector = np.load(path)
    except Exception:
        return None
    if vector.ndim != 1 or not np.isfinite(vector).all():
        return None
    return l2_normalize(vector.astype(np.float32))


def get_or_create_embedding(snapshot_path: Path, cache_dir: Path, model_name: str) -> tuple[np.ndarray, Path, bool]:
    cache_path = embedding_cache_path(snapshot_path, cache_dir, model_name)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cached = load_embedding(cache_path)
    if cached is not None:
        return cached, cache_path, True

    if cache_path.exists():
        cache_path.unlink(missing_ok=True)
    embedding = compute_opencv_embedding(snapshot_path)
    np.save(cache_path, embedding)
    return embedding, cache_path, False


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(l2_normalize(left), l2_normalize(right)))
