# Dashcam Vehicle Tracking - Phase 4

Local-first dashcam vehicle tracking, review, vehicle re-identification, and near-real-time monitoring. The offline YOLO pipeline still works, and Phase 4 adds live USB/RTSP/IP/video-file stream monitoring with multi-camera workers, live events, buffered clips, runtime health metrics, storage pruning, diagnostics, and a live dashboard view.

The system does not infer criminal intent. It does not perform face recognition or automatic driver identity attribution. `driver_label` remains a manual evidence field. Plate OCR is best-effort local evidence only.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Offline Processing

```powershell
python src/main.py --video videos/REC20260524-071700-3.mp4 --save-snapshots --save-clips
python src/batch_process.py --save-clips
python src/correlate.py --video videos/REC20260524-071700-3.mp4 --export-reports
```

ReID data is stored locally:

```text
data/vehicle_tracking.db
data/embeddings/
```

## Live Monitoring

Default live config:

```powershell
python src/live_monitor.py
```

Explicit config:

```powershell
python src/live_monitor.py --config config/live_config.yaml
```

Short validation run:

```powershell
python src/live_monitor.py --config config/live_config.yaml --duration-seconds 20
```

The default config uses the restored dashcam video as a simulated live stream. It also includes a disabled mock camera you can enable for synthetic testing.

## Camera Sources

`config/live_config.yaml` is JSON-compatible YAML. Example sources:

```json
{ "camera_id": "front_usb", "source": "0", "source_type": "webcam" }
{ "camera_id": "front_rtsp", "source": "rtsp://user:pass@192.168.1.20/stream1", "source_type": "rtsp" }
{ "camera_id": "drive_file", "source": "videos/test_dashcam.mp4", "source_type": "file", "simulate_realtime": true, "loop": true }
{ "camera_id": "mock", "source": "mock", "source_type": "mock" }
```

Each camera supports:

- `camera_id`
- `friendly_name`
- `source`
- `enabled`
- `fps_limit`
- `scale_width`
- `output_dir`
- per-camera `zones`

## Live Pipeline

Each enabled camera runs as isolated reader and processor threads:

```text
capture/reconnect -> frame queue -> resize/throttle -> YOLO tracking -> zones -> event scoring -> ReID -> SQLite -> clips/metrics/dashboard
```

The queue prevents a slow model from freezing capture. Streams reconnect automatically after failed reads. Stale tracks are cleaned up during long runs.

## Live Events

Configurable event types:

- `visible_duration`
- `same_zone_duration`
- `close_range_vehicle`
- `repeated_vehicle_appearance`
- `high_review_score`

Severity values:

- `INFO`
- `REVIEW`
- `IMPORTANT`

Events are review cues only. They do not assert wrongdoing.

## Clips And Recording

Event clips use a rolling frame buffer:

```json
"clips": {
  "enabled": true,
  "pre_roll_seconds": 10.0,
  "post_roll_seconds": 20.0,
  "fps": 15.0
}
```

Recording modes:

- `event_only` - only event clips.
- `always` - continuous segmented recording.
- `rolling_archive` - continuous segments plus pruning.

Storage policy:

```json
"recording": {
  "mode": "event_only",
  "root": "recordings",
  "max_storage_mb": 2048,
  "retention_days": 14,
  "segment_seconds": 300
}
```

## Dashboard

```powershell
streamlit run src/dashboard.py
```

Tabs:

- `Live Ops` - camera health, sessions, events, metrics, storage, snapshots, clips.
- `Track Review` - offline/correlated track review.
- `Persistent Vehicles` - `vehicle_global_####` browser.
- `Similarity Review` - side-by-side match review with merge/reject controls.
- `Timeline` - cross-video appearances.
- `CSV Fallback` - latest CSV outputs.

## Diagnostics

```powershell
python src/diagnostics.py
```

Outputs:

- OpenCV version
- PyTorch version
- CUDA availability
- GPU name and memory
- quick YOLO inference benchmark
- recommended profile

Profiles in `config/live_config.yaml`:

- `low_power`
- `balanced`
- `high_accuracy`

Profiles adjust model name, FPS limit, input scaling, and inference size.

## Zone Editor

```powershell
python src/tools/zone_editor.py --config config/live_config.yaml --camera-id camera_front --zone-name driveway
```

Click polygon points, press Enter to save, or Esc to cancel. The tool stores normalized polygon points back into the live config.

## Database Tables

Offline/ReID:

- `videos`
- `global_vehicles`
- `vehicle_tracks`
- `similarity_matches`
- `review_decisions`

Live operation:

- `live_sessions`
- `camera_states`
- `live_events`
- `runtime_metrics`
- `stream_reconnects`

## Reports

```powershell
python src/export_reports.py
```

Outputs:

```text
outputs/reports/persistent_vehicle_summary.csv
outputs/reports/persistent_vehicle_timeline.csv
outputs/reports/persistent_vehicle_report.html
```

## Troubleshooting

- If a USB camera does not open, try `"source": "1"` or `"source": "2"`.
- If RTSP drops often, lower `fps_limit` and `scale_width`.
- If GPU memory is tight, use `low_power`, `yolo11n.pt`, and smaller `imgsz`.
- If no clips are created, lower live event thresholds or offline `--review-min-seconds`.
- Check `logs/system.log` for reconnects, dropped frames, latency, and inference timing.
- Keep `data/embeddings/` to avoid recomputing ReID vectors.

## Limitations

- Live ReID is probabilistic and should be treated as a review lead.
- Similar vehicles can match incorrectly.
- Plate OCR is best-effort unless a dedicated plate model is added later.
- The live monitor is local-only and intentionally has no cloud dependency.
- Long-term accuracy depends on camera placement, lighting, zones, and thresholds.
