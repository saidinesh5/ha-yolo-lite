# ha-yolo-lite — Ultra-Lightweight CPU YOLOv8/v11 for Home Assistant

A minimal-footprint Home Assistant integration + **100% statically linked Modern C++20 (`FROM scratch`)** Docker / HAOS Add-on sidecar powered by **NCNN** (`libncnn.a`) — tiny ~5 MB container image, ~20–35 MB RSS, and **zero** ML packages inside Home Assistant Core.

## Architecture

- **Home Assistant Integration (`custom_components/ha_yolo_lite`)**: Pure-Python + PIL (`requirements: []`). Fetches snapshots from any HA camera entity or snapshot URL, POSTs them to the sidecar, updates entities, and serves a zero-copy passthrough JPEG when no objects are detected (or an annotated JPEG with bounding boxes when objects are detected).
- **YOLO Lite Inference Sidecar (`yolo_lite_sidecar/`)**: 100% statically linked Modern C++20 binary (`ncnn` + `stb_image` + `cpp-httplib` + `nlohmann/json`) running on `FROM scratch` (no OS, no shell, no Python, no `.so` files). Works as both a **Home Assistant OS Add-on** and a standalone Docker container.
- **Interactive GUI Area of Interest (ROI) Editor**: Built-in **YOLO ROI** sidebar panel (`/ha-yolo-lite-roi`) to draw rectangle or polygon detection zones directly on the live camera feed (`filter` or `crop` mode).
- **Home Assistant Entities**:
  - **Binary Sensors**: `Person Detected`, `Vehicle Detected`, `Target Detected`
  - **Sensors**: `Target Count` (with `detections` & `counts_by_class`), `Inference Time (ms)`, `Worker Memory (RSS MB)`
  - **Camera**: `Annotated` preview camera (zero-copy passthrough when no objects detected)
  - **Switch**: `Detection Enabled`
  - **Button**: `Scan Now` (manual trigger, also available via `ha_yolo_lite.scan_now` service)

## 1. Export a Tiny NCNN Model

On any machine with `ultralytics`:
```bash
yolo export model=yolov8n.pt format=ncnn imgsz=640 half=True
```
This creates `yolov8n_ncnn_model/` (`model.ncnn.param` + `model.ncnn.bin`).

## 2. Install the Inference Sidecar

### Option A: Home Assistant OS (HAOS) Add-on
1. Copy `yolov8n_ncnn_model/` to `/config/www/models/yolov8n_ncnn_model/` in Home Assistant.
2. In Home Assistant, go to **Settings → Add-ons → Add-on Store → ⋮ → Repositories** and add:
   ```text
   https://github.com/saidinesh5/ha-yolo-lite
   ```
3. Install **YOLO Lite Inference Sidecar (Static C++20)**, verify `model_dir` (`/homeassistant/www/models/yolov8n_ncnn_model`), and click **Start**.
4. *(Optional)* Pushing to GitHub triggers `.github/workflows/build-sidecar.yml`, which builds & publishes multi-arch (`amd64` + `aarch64`) `FROM scratch` images to GHCR (`ghcr.io/saidinesh5/ha-yolo-lite-sidecar-{arch}`). Uncomment `image:` in `yolo_lite_sidecar/config.yaml` once published for instant HAOS pulls.

### Option B: Standalone Docker / Docker Compose
```bash
mkdir -p yolo_lite_sidecar/models
cp -R /path/to/yolov8n_ncnn_model yolo_lite_sidecar/models/
cd yolo_lite_sidecar
docker compose up -d --build
curl http://127.0.0.1:8765/health
```

## 3. Install the Home Assistant Integration

1. Add `https://github.com/saidinesh5/ha-yolo-lite` as a Custom Repository (Integration) in **HACS** (or copy `custom_components/ha_yolo_lite` into `/config/custom_components/ha_yolo_lite`).
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration → YOLO Lite Object Detection**.
4. Set **YOLO Lite Sidecar URL** to `http://127.0.0.1:8765` (or your Docker host IP / HAOS add-on hostname).

## Running Tests Against the Static C++20 Docker Container

```bash
python3 -m unittest discover -v -s tests
```
