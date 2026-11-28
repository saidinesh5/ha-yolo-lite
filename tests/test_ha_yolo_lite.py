"""Unit and async tests for ha-yolo-lite."""
import io
import sys
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Stub package hierarchy so we can test without Home Assistant installed
pkg_cc = types.ModuleType("custom_components")
pkg_cc.__path__ = [str(ROOT / "custom_components")]
sys.modules["custom_components"] = pkg_cc

pkg_yolo = types.ModuleType("custom_components.ha_yolo_lite")
pkg_yolo.__path__ = [str(ROOT / "custom_components" / "ha_yolo_lite")]
sys.modules["custom_components.ha_yolo_lite"] = pkg_yolo

from custom_components.ha_yolo_lite.const import (  # noqa: E402
    CONF_ANNOTATE_IMAGE,
    CONF_CAMERA_ENTITY,
    CONF_CLASSES,
    CONF_NAME,
    CONF_POLL_INTERVAL,
    CONF_ROI,
    CONF_SNAPSHOT_INTERVAL,
    CONF_SUBPROCESS_MODE,
)
from custom_components.ha_yolo_lite.coordinator import (  # noqa: E402
    AsyncYoloCoordinator,
    resolve_class_ids,
)
from custom_components.ha_yolo_lite.detector import (  # noqa: E402
    Detection,
    DetectionResult,
    YoloLiteDetector,
    annotate_jpeg,
    parse_yolo_output,
)
from custom_components.ha_yolo_lite.roi import FULL_FRAME_ROI, parse_roi  # noqa: E402
from custom_components.ha_yolo_lite.worker import run_daemon_loop  # noqa: E402


def _make_dummy_jpeg(w: int = 320, h: int = 180) -> bytes:
    img = Image.new("RGB", (w, h), color=(30, 40, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestHaYoloLite(unittest.IsolatedAsyncioTestCase):
    def test_roi_rect_and_polygon(self) -> None:
        self.assertEqual(parse_roi(""), FULL_FRAME_ROI)

        rect = parse_roi("0.2, 0.5, 0.8, 1.0")
        self.assertFalse(rect.is_full_frame)
        self.assertEqual(rect.bounding_rect(), (0.2, 0.5, 0.8, 1.0))
        self.assertTrue(rect.contains_box(0.4, 0.4, 0.6, 0.9))   # bottom-center inside
        self.assertFalse(rect.contains_box(0.0, 0.0, 0.1, 0.2))  # completely outside

        poly = parse_roi("0.0,0.5; 1.0,0.5; 1.0,1.0; 0.0,1.0")
        self.assertTrue(poly.contains_point(0.5, 0.75))
        self.assertFalse(poly.contains_point(0.5, 0.25))

        with self.assertRaises(ValueError):
            parse_roi("0.8, 0.8, 0.2, 0.2")

    def test_yolo_output_parsing_nms_classes_and_roi(self) -> None:
        # Simulate YOLOv8/v11 output (1, 84, 5) with normalized cx, cy, w, h
        raw = np.zeros((1, 84, 5), dtype=np.float32)

        # Box 0: person (class 0) inside bottom-half ROI, score 0.90
        raw[0, 0:4, 0] = [0.50, 0.70, 0.20, 0.40]
        raw[0, 4 + 0, 0] = 0.90

        # Box 1: overlapping duplicate person (should be suppressed by NMS), score 0.75
        raw[0, 0:4, 1] = [0.51, 0.71, 0.20, 0.40]
        raw[0, 4 + 0, 1] = 0.75

        # Box 2: car (class 2) inside ROI, score 0.82
        raw[0, 0:4, 2] = [0.25, 0.80, 0.30, 0.25]
        raw[0, 4 + 2, 2] = 0.82

        # Box 3: dog (class 16) — NOT in People & Vehicles target set
        raw[0, 0:4, 3] = [0.50, 0.80, 0.15, 0.15]
        raw[0, 4 + 16, 3] = 0.95

        # Box 4: person (class 0) OUTSIDE ROI (top-left sky)
        raw[0, 0:4, 4] = [0.10, 0.10, 0.10, 0.10]
        raw[0, 4 + 0, 4] = 0.88

        roi = parse_roi("0.0, 0.5, 1.0, 1.0")
        target_ids = resolve_class_ids(["person", "bicycle", "car", "motorcycle", "bus", "truck"])
        dets = parse_yolo_output(
            raw_output=raw,
            input_w=640,
            input_h=640,
            target_class_ids=target_ids,
            confidence_threshold=0.40,
            iou_threshold=0.45,
            roi=roi,
        )

        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].class_name, "person")
        self.assertAlmostEqual(dets[0].confidence, 0.90, places=2)
        self.assertEqual(dets[1].class_name, "car")
        self.assertAlmostEqual(dets[1].confidence, 0.82, places=2)

    def test_yolo_onnx_pixel_coords_and_crop_remap(self) -> None:
        # Pixel-space ONNX output (1, 84, 1) on 320x320 crop of right half (0.5..1.0)
        raw = np.zeros((1, 84, 1), dtype=np.float32)
        raw[0, 0:4, 0] = [160.0, 160.0, 160.0, 160.0]  # center 0.5, 0.5 -> [0.25..0.75] in crop
        raw[0, 4 + 2, 0] = 0.85

        dets = parse_yolo_output(
            raw_output=raw,
            input_w=320,
            input_h=320,
            target_class_ids={0, 2},
            confidence_threshold=0.40,
            crop_rect=(0.5, 0.0, 1.0, 1.0),
        )
        self.assertEqual(len(dets), 1)
        # Remapped x: 0.5 + 0.25*0.5 = 0.625 .. 0.5 + 0.75*0.5 = 0.875
        self.assertAlmostEqual(dets[0].x1, 0.625, places=3)
        self.assertAlmostEqual(dets[0].x2, 0.875, places=3)

    def test_annotate_jpeg(self) -> None:
        jpeg = _make_dummy_jpeg(320, 180)
        roi = parse_roi("0.1, 0.2, 0.9, 0.95")
        dets = [Detection(0, "person", 0.91, 0.3, 0.3, 0.6, 0.9)]
        out = annotate_jpeg(jpeg, dets, roi=roi)
        self.assertTrue(out.startswith(b"\xff\xd8"))
        with Image.open(io.BytesIO(out)) as img:
            self.assertEqual(img.size, (320, 180))

    async def test_coordinator_deduce_interval_and_scan(self) -> None:
        # Mock HA state machine with a camera exposing snapshot_cache_ttl=30
        class _FakeState:
            attributes = {"snapshot_cache_ttl": 30}

        class _FakeStates:
            def get(self, entity_id: str) -> _FakeState | None:
                return _FakeState() if entity_id == "camera.driveway" else None

        class _FakeHass:
            states = _FakeStates()

        coord = AsyncYoloCoordinator(
            _FakeHass(),
            {
                CONF_NAME: "Driveway YOLO",
                CONF_CAMERA_ENTITY: "camera.driveway",
                CONF_POLL_INTERVAL: 10,
                CONF_SNAPSHOT_INTERVAL: 0,  # auto-deduce from camera.driveway
                CONF_CLASSES: ["person", "car"],
                CONF_ROI: "0.0, 0.4, 1.0, 1.0",
                CONF_SUBPROCESS_MODE: False,
                CONF_ANNOTATE_IMAGE: True,
            },
        )
        # Should deduce max(10, 30) == 30s
        self.assertEqual(coord.deduce_effective_poll_interval(), 30)

        # Mock snapshot fetch + inference
        jpeg = _make_dummy_jpeg()

        async def _fake_fetch() -> bytes:
            return jpeg

        async def _fake_infer(_data: bytes) -> DetectionResult:
            return DetectionResult(
                detections=[Detection(0, "person", 0.88, 0.4, 0.5, 0.6, 0.95)],
                inference_ms=42.5,
                rss_mb=24.3,
                orig_width=320,
                orig_height=180,
            )

        coord._fetch_snapshot_bytes = _fake_fetch  # type: ignore[method-assign]
        coord._run_inference_in_process = _fake_infer  # type: ignore[method-assign]

        res = await coord.async_scan_once()
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.person_detected)
        self.assertFalse(res.vehicle_detected)
        self.assertEqual(res.counts_by_class, {"person": 1})
        self.assertIsNotNone(coord.last_annotated_jpeg)
        assert coord.last_annotated_jpeg is not None
        self.assertTrue(coord.last_annotated_jpeg.startswith(b"\xff\xd8"))

        # Disabling stops scans cleanly
        await coord.async_set_enabled(False)
        self.assertFalse(coord.is_enabled)
        self.assertIsNone(await coord.async_scan_once())

    def test_preallocated_buffer_reuse_and_daemon_protocol(self) -> None:
        import json
        import struct

        # 1. Verify _preprocess reuses the exact same pre-allocated buffers across frames
        det = YoloLiteDetector(model_path="dummy.tflite", backend="tflite")
        det._input_h = 320
        det._input_w = 320
        det._input_dtype = np.float32
        det._in_details = {"quantization": (0.0, 0)}
        det._allocate_reusable_buffers()

        jpeg = _make_dummy_jpeg(320, 180)
        buf1, _, _, _ = det._preprocess(jpeg, FULL_FRAME_ROI, "filter")
        buf2, _, _, _ = det._preprocess(jpeg, FULL_FRAME_ROI, "filter")
        self.assertIs(buf1, buf2)
        self.assertEqual(buf1.ctypes.data, buf2.ctypes.data)

        # 2. Verify persistent daemon framing handles 2 sequential frames and exits cleanly on 0
        class _FakeDetector:
            def __init__(self) -> None:
                self.calls = 0

            def detect_bytes(self, **_kwargs) -> DetectionResult:
                self.calls += 1
                return DetectionResult(
                    detections=[Detection(0, "person", 0.9, 0.2, 0.2, 0.5, 0.8)],
                    inference_ms=12.0,
                    rss_mb=22.5,
                    orig_width=320,
                    orig_height=180,
                )

        meta = json.dumps({"classes": [0, 2], "confidence": 0.4}).encode("utf-8")
        frame = (
            struct.pack("!I", len(meta))
            + meta
            + struct.pack("!I", len(jpeg))
            + jpeg
        )
        in_stream = io.BytesIO(frame + frame + struct.pack("!I", 0))
        out_stream = io.BytesIO()
        fake_det = _FakeDetector()
        rc = run_daemon_loop(fake_det, in_stream, out_stream)  # type: ignore[arg-type]
        self.assertEqual(rc, 0)
        self.assertEqual(fake_det.calls, 2)

        out_stream.seek(0)
        for _ in range(2):
            (rlen,) = struct.unpack("!I", out_stream.read(4))
            resp = json.loads(out_stream.read(rlen).decode("utf-8"))
            self.assertTrue(resp["person_detected"])
            self.assertEqual(resp["rss_mb"], 22.5)

    def test_real_snapshot_jpg_onnx_detection(self) -> None:
        """End-to-end detection test on object-detection/snapshot.jpg using yolov8n_scanout_int8.onnx."""
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed in this Python environment")

        od_dir = Path(__file__).resolve().parents[2] / "object-detection"
        img_path = od_dir / "snapshot.jpg"
        model_path = od_dir / "yolov8n_scanout_int8.onnx"
        if not img_path.exists() or not model_path.exists():
            self.skipTest(f"Sample image or ONNX model missing ({img_path}, {model_path})")

        jpeg = img_path.read_bytes()
        det = YoloLiteDetector(str(model_path), backend="onnx", num_threads=2)
        det.load()
        try:
            res = det.detect_bytes(
                jpeg,
                target_class_ids={0, 1, 2, 3, 5, 7},
                confidence_threshold=0.30,
            )
            summary = [
                f"{d.class_name}({d.confidence:.2f})@[{d.x1:.2f},{d.y1:.2f},{d.x2:.2f},{d.y2:.2f}]"
                for d in res.detections
            ]
            print(
                f"\n[snapshot.jpg] {res.orig_width}x{res.orig_height}, "
                f"{res.inference_ms:.1f}ms, RSS={res.rss_mb:.1f}MB -> {summary}"
            )
            self.assertGreaterEqual(len(res.detections), 1)
            self.assertTrue(res.vehicle_detected)
            self.assertIn("car", [d.class_name for d in res.detections])

            annotated = annotate_jpeg(jpeg, res.detections)
            self.assertTrue(annotated.startswith(b"\xff\xd8"))
        finally:
            det.unload()


if __name__ == "__main__":
    unittest.main()
