from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Zone:
    name: str
    zone_type: str
    normalized: bool
    points: tuple[tuple[float, float], ...] = ()
    rect: tuple[float, float, float, float] | None = None


def load_zones(raw_zones: list[dict[str, Any]] | None) -> list[Zone]:
    zones: list[Zone] = []
    for raw in raw_zones or []:
        name = str(raw.get("name", "")).strip()
        if not name:
            continue

        zone_type = str(raw.get("type", "polygon")).lower()
        normalized = bool(raw.get("normalized", False))
        if zone_type == "rectangle":
            rect_values = raw.get("rect")
            if not isinstance(rect_values, list) or len(rect_values) != 4:
                continue
            rect = tuple(float(value) for value in rect_values)
            zones.append(Zone(name=name, zone_type=zone_type, normalized=normalized, rect=rect))
            continue

        point_values = raw.get("points", [])
        if not isinstance(point_values, list) or len(point_values) < 3:
            continue
        points = tuple((float(point[0]), float(point[1])) for point in point_values if len(point) == 2)
        if len(points) >= 3:
            zones.append(Zone(name=name, zone_type="polygon", normalized=normalized, points=points))
    return zones


def scale_point(point: tuple[float, float], width: int, height: int, normalized: bool) -> tuple[float, float]:
    if not normalized:
        return point
    return point[0] * width, point[1] * height


def point_in_polygon(x: float, y: float, points: tuple[tuple[float, float], ...]) -> bool:
    inside = False
    j = len(points) - 1
    for i, point in enumerate(points):
        xi, yi = point
        xj, yj = points[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def zone_for_point(x: float, y: float, zones: list[Zone], width: int, height: int) -> str:
    for zone in zones:
        if zone.zone_type == "rectangle" and zone.rect is not None:
            x1, y1, x2, y2 = zone.rect
            if zone.normalized:
                x1, y1 = x1 * width, y1 * height
                x2, y2 = x2 * width, y2 * height
            if min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
                return zone.name
            continue

        scaled_points = tuple(scale_point(point, width, height, zone.normalized) for point in zone.points)
        if point_in_polygon(x, y, scaled_points):
            return zone.name
    return "unknown"
