# `ha-yolo-lite` — Ultra-Lightweight CPU YOLOv8/v11 Home Assistant Integration

A minimal-memory Home Assistant custom integration for running **YOLOv8 / YOLOv11** object detection on **CPU** using **LiteRT / TFLite** (`.tflite`) or **ONNX Runtime** (`.onnx`), engineered to stay **under 25–50 MB RAM** (and **0 MB idle RAM** in isolated subprocess mode).

## Why It Stays Under 25–50 MB RAM

- **No PyTorch, no Ultralytics, no OpenCV**: Uses only the lightweight C++ LiteRT/TFLite or ONNX Runtime binary engine + `PIL` (`Image.draft()` DCT-scaled JPEG decoding) + vectorized NumPy NMS.
- **Persistent Pre-Allocated Worker (`subprocess_mode: true`, default)**: Runs one long-lived isolated worker process (`worker.py --daemon`) that loads the model and pre-allocates its input/scratch NumPy buffers **once**, then reuses those buffers in-place for every frame over binary length-prefixed `stdin`/`stdout` framing — avoiding per-poll spawn/reload overhead, keeping RSS flat (**~20–35 MB**), and preventing heap fragmentation in Home Assistant's main process.
- **In-Process Mode (`subprocess_mode: false`)**: Runs the same pre-allocated `YoloLiteDetector` directly in Home Assistant's executor thread.

## Features

- **Flexible Snapshot Source**: Select any existing Home Assistant `camera.*` entity (e.g., from `ha-dh-proxy`) **or** provide a direct HTTP Snapshot URL. Automatically deduces the source camera's `snapshot_cache_ttl` / `scan_interval` when `snapshot_interval` is `0`.
- **Configurable Polling & On-Demand Service**: Set `poll_interval` (seconds, or `0` for manual/automation-only via `ha_yolo_lite.scan_now`).
- **Classes of Interest**: Defaults to **People & Vehicles** (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck` — COCO IDs `0, 1, 2, 3, 5, 7`), customizable via the Setup/Options Wizard.
- **Interactive GUI Area of Interest (ROI) Editor**: Registers a native **YOLO ROI** panel in your Home Assistant sidebar (`/ha-yolo-lite-roi`) where you can drag a rectangle (or click polygon corners) directly on the live camera feed and click **Save ROI to Home Assistant** — updating the detector immediately with zero YAML editing. Supports both `filter` mode (bottom-center/center inside zone) and `crop` mode (crops the snapshot before inference).
- **Home Assistant Entities**:
  - **Binary Sensors**: `Person Detected`, `Vehicle Detected`, `Target Detected`
  - **Sensors**: `Target Count` (with full `detections` JSON & `counts_by_class` attributes), `Inference Time (ms)`, `Worker Memory (RSS MB)`
  - **Camera**: `Annotated` preview camera showing the ROI and detected bounding boxes
  - **Switch**: `Detection Enabled` switch to pause/resume polling cleanly
  - **Button**: `Scan Now` button to manually fetch a snapshot and run detection on demand (also available via `ha_yolo_lite.scan_now` service)

## Exporting a Tiny INT8 YOLOv8n / YOLO11n Model (~3 MB)

On any workstation with `ultralytics`:

```bash
yolo export model=yolov8n.pt format=tflite int8=True imgsz=320
# or 640x640:
yolo export model=yolov8n.pt format=tflite int8=True imgsz=640
```

You can **upload the resulting `.tflite` or `.onnx` file directly in the Home Assistant Setup/Options Wizard** (it is saved automatically to `/config/www/models/`), or manually copy it to `/config/www/models/yolov8n_int8.tflite`.

## Installation

1. Copy `custom_components/ha_yolo_lite` into your Home Assistant `config/custom_components/ha_yolo_lite` directory (or add via HACS).
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration → YOLO Lite Object Detection (`ha-yolo-lite`)**.
