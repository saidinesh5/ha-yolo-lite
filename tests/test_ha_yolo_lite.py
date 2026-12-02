"""
Unit + live Docker Sidecar end-to-end tests for ha-yolo-lite.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types
import unittest
import urllib.request

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OD_DIR = REPO_ROOT.parent / "object-detection"
SIDECAR_DIR = REPO_ROOT / "yolo_lite_sidecar"

# Register lightweight stub namespace packages so tests don't require Home Assistant installed
cc = types.ModuleType("custom_components")
cc.__path__ = [str(REPO_ROOT / "custom_components")]
pkg = types.ModuleType("custom_components.ha_yolo_lite")
pkg.__path__ = [str(REPO_ROOT / "custom_components" / "ha_yolo_lite")]
sys.modules["custom_components"] = cc
sys.modules["custom_components.ha_yolo_lite"] = pkg

from custom_components.ha_yolo_lite.coordinator import AsyncYoloCoordinator  # noqa: E402
from custom_components.ha_yolo_lite.detector import (  # noqa: E402
    Detection,
    annotate_jpeg,
)
from custom_components.ha_yolo_lite.roi import parse_roi  # noqa: E402


def _make_dummy_jpeg(width: int = 320, height: int = 180) -> bytes:
    img = Image.new("RGB", (width, height), color=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class TestHaYoloLiteUnit(unittest.TestCase):
    def test_roi_rect_and_polygon(self) -> None:
        full = parse_roi("")
        self.assertTrue(full.is_full_frame)
        self.assertTrue(full.contains_box(0.1, 0.1, 0.2, 0.2))

        rect = parse_roi("0.2, 0.3, 0.8, 0.9")
        self.assertFalse(rect.is_full_frame)
        self.assertEqual(rect.bounding_rect(), (0.2, 0.3, 0.8, 0.9))
        self.assertTrue(rect.contains_box(0.4, 0.4, 0.6, 0.85))
        self.assertFalse(rect.contains_box(0.0, 0.0, 0.1, 0.1))

        tri = parse_roi("0.5,0.1; 0.9,0.9; 0.1,0.9")
        self.assertTrue(tri.contains_box(0.45, 0.5, 0.55, 0.8))
        self.assertFalse(tri.contains_box(0.0, 0.0, 0.1, 0.1))

        with self.assertRaises(ValueError):
            parse_roi("0.8,0.8,0.2,0.2")

    def test_annotate_jpeg(self) -> None:
        raw = _make_dummy_jpeg()
        dets = [Detection(0, "person", 0.92, 0.1, 0.2, 0.5, 0.8)]
        out = annotate_jpeg(raw, dets, roi=parse_roi("0.05,0.05,0.95,0.95"))
        self.assertTrue(out.startswith(b"\xff\xd8"))
        self.assertNotEqual(out, raw)

    def test_coordinator_deduce_interval(self) -> None:
        class _FakeState:
            def __init__(self, attrs):
                self.attributes = attrs

        class _FakeStates:
            def get(self, entity_id):
                return _FakeState({"snapshot_cache_ttl": 30})

        class _FakeHass:
            states = _FakeStates()

        coord = AsyncYoloCoordinator(
            hass=_FakeHass(),
            config={
                "name": "Driveway",
                "camera_entity": "camera.driveway",
                "poll_interval": 10,
                "snapshot_interval": 0,
                "sidecar_url": "http://127.0.0.1:8765",
            },
        )
        self.assertEqual(coord.deduce_effective_poll_interval(), 30)


class TestDockerSidecarEndToEnd(unittest.TestCase):
    """End-to-end tests running directly against the Debian-slim YOLO Docker container."""

    sidecar_url: str = ""
    _container_id: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        env_url = os.environ.get("YOLO_SIDECAR_URL", "").strip().rstrip("/")
        if env_url:
            cls.sidecar_url = env_url
            return

        if not shutil.which("docker"):
            raise unittest.SkipTest("docker CLI not found (set YOLO_SIDECAR_URL to test a running container)")

        # Build the 100% static C++20 FROM scratch sidecar image (with bundled NCNN model)
        build = subprocess.run(
            ["docker", "build", "-t", "ha-yolo-lite-sidecar:test", str(SIDECAR_DIR)],
            capture_output=True,
            text=True,
        )
        if build.returncode != 0:
            raise RuntimeError(f"docker build failed:\n{build.stdout}\n{build.stderr}")

        # Run container with NO volume mounts to verify the bundled /models/yolov8n_ncnn_model works out of the box
        run = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "-p",
                "127.0.0.1::8765",
                "ha-yolo-lite-sidecar:test",
            ],
            capture_output=True,
            text=True,
        )
        if run.returncode != 0:
            raise RuntimeError(f"docker run failed:\n{run.stderr}")
        cls._container_id = run.stdout.strip()

        port_proc = subprocess.run(
            ["docker", "port", cls._container_id, "8765/tcp"],
            capture_output=True,
            text=True,
            check=True,
        )
        host_port = port_proc.stdout.strip().splitlines()[0].rsplit(":", 1)[-1]
        cls.sidecar_url = f"http://127.0.0.1:{host_port}"

        # Wait for /health to respond 200
        deadline = time.time() + 30.0
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{cls.sidecar_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(0.5)
        cls.tearDownClass()
        raise RuntimeError(f"Sidecar container did not become healthy: {last_err}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._container_id:
            subprocess.run(
                ["docker", "stop", "-t", "2", cls._container_id],
                capture_output=True,
                text=True,
            )
            cls._container_id = None

    def test_sidecar_health(self) -> None:
        with urllib.request.urlopen(f"{self.sidecar_url}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["backend"], "ncnn")
        self.assertGreater(health["rss_mb"], 0)
        print(f"\n[Docker /health] {health}")

    def test_coordinator_scan_snapshot_jpg(self) -> None:
        snap_path = OD_DIR / "snapshot.jpg"
        if not snap_path.exists():
            self.skipTest(f"snapshot.jpg not found at {snap_path}")
        raw_jpeg = snap_path.read_bytes()

        coord = AsyncYoloCoordinator(
            hass=None,
            config={
                "name": "Docker Snapshot Test",
                "sidecar_url": self.sidecar_url,
                "classes": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
                "confidence": 0.30,
                "poll_interval": 0,
                "annotate_image": True,
            },
        )

        async def _fake_fetch() -> bytes:
            return raw_jpeg

        coord._fetch_snapshot_bytes = _fake_fetch  # type: ignore[method-assign]
        res = asyncio.run(coord.async_scan_once())
        self.assertIsNotNone(res)
        assert res is not None
        summary = [
            f"{d.class_name}({d.confidence:.2f})@[{d.x1:.2f},{d.y1:.2f},{d.x2:.2f},{d.y2:.2f}]"
            for d in res.detections
        ]
        print(
            f"\n[Docker snapshot.jpg] {res.orig_width}x{res.orig_height}, "
            f"{res.inference_ms:.1f}ms, sidecar RSS={res.rss_mb:.1f}MB -> {summary}"
        )
        self.assertTrue(res.vehicle_detected)
        self.assertIn("car", [d.class_name for d in res.detections])
        self.assertIsNotNone(coord.last_annotated_jpeg)
        self.assertTrue(coord.last_annotated_jpeg.startswith(b"\xff\xd8"))
        self.assertNotEqual(coord.last_annotated_jpeg, raw_jpeg)

    def test_coordinator_zero_copy_passthrough_when_no_detections(self) -> None:
        blank_jpeg = _make_dummy_jpeg()
        coord = AsyncYoloCoordinator(
            hass=None,
            config={
                "name": "Passthrough Test",
                "sidecar_url": self.sidecar_url,
                "classes": ["person", "car"],
                "confidence": 0.90,
                "poll_interval": 0,
                "annotate_image": True,
            },
        )

        async def _fake_fetch() -> bytes:
            return blank_jpeg

        coord._fetch_snapshot_bytes = _fake_fetch  # type: ignore[method-assign]
        res = asyncio.run(coord.async_scan_once())
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(len(res.detections), 0)
        # Zero-copy passthrough: exact same bytes object when no objects detected
        self.assertIs(coord.last_annotated_jpeg, blank_jpeg)

    def test_sidecar_roi_filter_and_crop(self) -> None:
        snap_path = OD_DIR / "snapshot.jpg"
        if not snap_path.exists():
            self.skipTest(f"snapshot.jpg not found at {snap_path}")
        raw_jpeg = snap_path.read_bytes()

        for mode in ("filter", "crop"):
            coord = AsyncYoloCoordinator(
                hass=None,
                config={
                    "name": f"ROI {mode}",
                    "sidecar_url": self.sidecar_url,
                    "classes": ["person", "car"],
                    "confidence": 0.30,
                    "roi": "0.0,0.0,0.05,0.05",
                    "roi_mode": mode,
                    "poll_interval": 0,
                },
            )
            res = asyncio.run(coord._run_inference_remote(raw_jpeg))
            self.assertEqual(len(res.detections), 0)

    def test_sidecar_custom_model_upload_and_reset(self) -> None:
        model_dir = SIDECAR_DIR / "models" / "yolov8n_ncnn_model"
        param_bytes = (model_dir / "model.ncnn.param").read_bytes()
        bin_bytes = (model_dir / "model.ncnn.bin").read_bytes()

        boundary = "----HaYoloLiteTestBoundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="param"; filename="model.ncnn.param"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + param_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="bin"; filename="model.ncnn.bin"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + bin_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="input_size"\r\n\r\n'
            f"640\r\n--{boundary}--\r\n"
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.sidecar_url}/model",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            uploaded = json.loads(r.read().decode("utf-8"))
        self.assertEqual(uploaded["status"], "ok")
        self.assertIn("custom_model", uploaded["model"])

        # Verify detection still works after hot-swap
        snap_path = OD_DIR / "snapshot.jpg"
        if snap_path.exists():
            coord = AsyncYoloCoordinator(
                hass=None,
                config={
                    "name": "Custom Model Test",
                    "sidecar_url": self.sidecar_url,
                    "classes": ["person", "car"],
                    "confidence": 0.30,
                    "poll_interval": 0,
                },
            )
            res = asyncio.run(coord._run_inference_remote(snap_path.read_bytes()))
            self.assertTrue(res.vehicle_detected)

        # Reset back to bundled default model
        del_req = urllib.request.Request(f"{self.sidecar_url}/model", method="DELETE")
        with urllib.request.urlopen(del_req, timeout=15) as r:
            reset = json.loads(r.read().decode("utf-8"))
        self.assertEqual(reset["status"], "ok")
        self.assertIn("/models/yolov8n_ncnn_model", reset["model"])


if __name__ == "__main__":
    unittest.main()
