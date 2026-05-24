from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LiveTrackState:
    track_id: int
    class_name: str
    first_seen_monotonic: float
    last_seen_monotonic: float
    first_seen_wall: str
    confidence_sum: float = 0.0
    frames_seen: int = 0
    current_zone: str = "unknown"
    zone_since_monotonic: float = 0.0
    box_area_ratio: float = 0.0
    avg_centeredness: float = 0.0
    movement_estimate: str = "unknown"
    last_event_times: dict[str, float] = field(default_factory=dict)

    def update(
        self,
        now_monotonic: float,
        confidence: float,
        zone: str,
        box_area_ratio: float,
        centeredness: float,
    ) -> None:
        self.last_seen_monotonic = now_monotonic
        self.confidence_sum += confidence
        self.frames_seen += 1
        self.box_area_ratio = box_area_ratio
        self.avg_centeredness = ((self.avg_centeredness * (self.frames_seen - 1)) + centeredness) / max(1, self.frames_seen)
        if zone != self.current_zone:
            self.current_zone = zone
            self.zone_since_monotonic = now_monotonic

    @property
    def visible_seconds(self) -> float:
        return max(0.0, self.last_seen_monotonic - self.first_seen_monotonic)

    @property
    def avg_confidence(self) -> float:
        return self.confidence_sum / max(1, self.frames_seen)


def review_score(track: LiveTrackState, repeated_count: int = 0) -> float:
    visible_component = min(1.0, track.visible_seconds / 10.0) * 25
    confidence_component = min(1.0, track.avg_confidence) * 20
    center_component = min(1.0, max(0.0, track.avg_centeredness)) * 15
    size_component = min(1.0, track.box_area_ratio / 0.08) * 15
    repeat_component = min(1.0, repeated_count / 3.0) * 15
    zone_component = min(1.0, max(0.0, track.last_seen_monotonic - track.zone_since_monotonic) / 20.0) * 10
    return round(visible_component + confidence_component + center_component + size_component + repeat_component + zone_component, 2)


def maybe_events(
    camera_id: str,
    track: LiveTrackState,
    now_monotonic: float,
    config: dict[str, Any],
    repeated_count: int = 0,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    cooldown = float(config.get("cooldown_seconds", 60.0))

    def can_emit(event_type: str) -> bool:
        last = track.last_event_times.get(event_type, -1e9)
        if now_monotonic - last < cooldown:
            return False
        track.last_event_times[event_type] = now_monotonic
        return True

    score = review_score(track, repeated_count)
    base = {
        "camera_id": camera_id,
        "local_track_id": track.track_id,
        "class_name": track.class_name,
        "zone": track.current_zone,
        "movement_estimate": track.movement_estimate,
        "confidence": round(track.avg_confidence, 4),
        "visible_seconds": round(track.visible_seconds, 3),
        "review_score": score,
    }

    if track.visible_seconds >= float(config.get("visible_seconds", 10.0)) and can_emit("visible_duration"):
        events.append(
            {
                **base,
                "event_type": "visible_duration",
                "severity": "REVIEW",
                "description": f"Vehicle visible for {track.visible_seconds:.1f}s.",
            }
        )

    same_zone_seconds = now_monotonic - track.zone_since_monotonic
    if same_zone_seconds >= float(config.get("same_zone_seconds", 20.0)) and can_emit("same_zone_duration"):
        events.append(
            {
                **base,
                "event_type": "same_zone_duration",
                "severity": "REVIEW",
                "description": f"Vehicle remained in {track.current_zone} for {same_zone_seconds:.1f}s.",
            }
        )

    if track.box_area_ratio >= float(config.get("close_box_area_ratio", 0.18)) and can_emit("close_range_vehicle"):
        events.append(
            {
                **base,
                "event_type": "close_range_vehicle",
                "severity": "IMPORTANT",
                "description": "Large close-range vehicle detection.",
            }
        )

    if score >= float(config.get("high_review_score", 70.0)) and can_emit("high_review_score"):
        events.append(
            {
                **base,
                "event_type": "high_review_score",
                "severity": "IMPORTANT",
                "description": f"High review score: {score:.1f}.",
            }
        )

    if repeated_count > 0 and can_emit("repeated_vehicle_appearance"):
        events.append(
            {
                **base,
                "event_type": "repeated_vehicle_appearance",
                "severity": "REVIEW",
                "description": "Likely repeated vehicle appearance.",
            }
        )

    return events
