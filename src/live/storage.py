from __future__ import annotations

import time
from pathlib import Path


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def prune_storage(root: Path, max_storage_mb: float, retention_days: float) -> tuple[int, int]:
    root.mkdir(parents=True, exist_ok=True)
    now = time.time()
    removed_files = 0
    removed_bytes = 0

    retention_seconds = max(0.0, retention_days) * 86400
    files = sorted((file for file in root.rglob("*") if file.is_file()), key=lambda item: item.stat().st_mtime)
    for file in files:
        if retention_seconds and now - file.stat().st_mtime > retention_seconds:
            size = file.stat().st_size
            file.unlink(missing_ok=True)
            removed_files += 1
            removed_bytes += size

    max_bytes = int(max_storage_mb * 1024 * 1024)
    if max_bytes <= 0:
        return removed_files, removed_bytes

    files = sorted((file for file in root.rglob("*") if file.is_file()), key=lambda item: item.stat().st_mtime)
    total = directory_size_bytes(root)
    for file in files:
        if total <= max_bytes:
            break
        size = file.stat().st_size
        file.unlink(missing_ok=True)
        total -= size
        removed_files += 1
        removed_bytes += size
    return removed_files, removed_bytes
