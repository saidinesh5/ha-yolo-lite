"""Async Coordinator for ha-yolo-lite object detection."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .const import (
    BACKEND_AUTO,
    CLASS_NAME_TO_ID,
    CONF_ANNOTATE_IMAGE,
    CONF_CAMERA_ENTITY,
    CONF_CLASSES,
    CONF_CONFIDENCE,
    CONF_ENABLED,
    CONF_IOU_THRESHOLD,
    CONF_MODEL_PATH,
    CONF_NAME,
    CONF_NUM_THREADS,
    CONF_POLL_INTERVAL,
    CONF_ROI,
    CONF_ROI_MODE,
    CONF_RUNTIME_BACKEND,
    CONF_SNAPSHOT_INTERVAL,
    CONF_SNAPSHOT_URL,
    CONF_SUBPROCESS_MODE,
    DEFAULT_ANNOTATE_IMAGE,
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DEFAULT_NAME,
    DEFAULT_NUM_THREADS,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_ROI,
    DEFAULT_ROI_MODE,
    DEFAULT_SNAPSHOT_INTERVAL,
    DEFAULT_SUBPROCESS_MODE,
    DEFAULT_TARGET_CLASSES,
)
from .detector import (
    Detection,
    DetectionResult,
    YoloLiteDetector,
    annotate_jpeg,
)
from .roi import parse_roi

_LOGGER = logging.getLogger(__name__)


def resolve_class_ids(classes_cfg: Any) -> set[int]:
    """Convert list of class names or integer IDs into a set of COCO integer class IDs."""
    if not classes_cfg:
        classes_cfg = DEFAULT_TARGET_CLASSES
    ids: set[int] = set()
    for item in classes_cfg:
        s = str(item).strip().lower()
        if s.isdigit():
            ids.add(int(s))
        elif s in CLASS_NAME_TO_ID:
            ids.add(CLASS_NAME_TO_ID[s])
    return ids or {0, 1, 2, 3, 5, 7}


class AsyncYoloCoordinator:
    """
    Polls a Home Assistant Camera entity or Snapshot URL on `poll_interval`,
    runs ultra-lightweight CPU YOLOv8/v11 inference (via isolated subprocess or
    resident TFLite/ONNX engine), and pushes results to HA entities.
    """

    def __init__(self, hass: Any, config: dict[str, Any]) -> None:
        self.hass = hass
        self.config = dict(config)
        self.name: str = str(config.get(CONF_NAME, DEFAULT_NAME)).strip() or DEFAULT_NAME
        self.camera_entity: str = str(config.get(CONF_CAMERA_ENTITY, "")).strip()
        self.snapshot_url: str = str(config.get(CONF_SNAPSHOT_URL, "")).strip()
        self.snapshot_interval: int = max(
            0, int(config.get(CONF_SNAPSHOT_INTERVAL, DEFAULT_SNAPSHOT_INTERVAL))
        )
        self.poll_interval: int = max(
            0, int(config.get(CONF_POLL_INTERVAL, DEFAULT_POLL_INTERVAL))
        )
        self.model_path: str = str(config.get(CONF_MODEL_PATH, DEFAULT_MODEL_PATH)).strip()
        self.backend: str = str(config.get(CONF_RUNTIME_BACKEND, BACKEND_AUTO)).strip()
        self.num_threads: int = max(1, int(config.get(CONF_NUM_THREADS, DEFAULT_NUM_THREADS)))
        self.target_class_ids: set[int] = resolve_class_ids(config.get(CONF_CLASSES))
        self.confidence: float = float(config.get(CONF_CONFIDENCE, DEFAULT_CONFIDENCE))
        self.iou_threshold: float = float(config.get(CONF_IOU_THRESHOLD, DEFAULT_IOU_THRESHOLD))
        self.roi_spec: str = str(config.get(CONF_ROI, DEFAULT_ROI)).strip()
        self.roi_mode: str = str(config.get(CONF_ROI_MODE, DEFAULT_ROI_MODE)).strip()
        self.subprocess_mode: bool = bool(
            config.get(CONF_SUBPROCESS_MODE, DEFAULT_SUBPROCESS_MODE)
        )
        self.annotate_image: bool = bool(
            config.get(CONF_ANNOTATE_IMAGE, DEFAULT_ANNOTATE_IMAGE)
        )
        self._enabled: bool = bool(config.get(CONF_ENABLED, True))

        # Runtime state
        self._detector: Optional[YoloLiteDetector] = None
        self._worker_proc: Optional[asyncio.subprocess.Process] = None
        self._scan_lock = asyncio.Lock()
        self._poll_task: Optional[asyncio.Task] = None
        self._stopped: bool = False
        self._state_listeners: set[Callable[[], None]] = set()

        self.last_result: Optional[DetectionResult] = None
        self.last_raw_jpeg: Optional[bytes] = None
        self.last_annotated_jpeg: Optional[bytes] = None
        self.last_scan_epoch: float = 0.0
        self.last_error: str = ""
        self._consecutive_errors: int = 0

    def register_state_listener(self, cb: Callable[[], None]) -> Callable[[], None]:
        self._state_listeners.add(cb)

        def _unsub() -> None:
            self._state_listeners.discard(cb)

        return _unsub

    def _notify_listeners(self) -> None:
        for cb in list(self._state_listeners):
            try:
                cb()
            except Exception:
                pass

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def is_available(self) -> bool:
        return not self._stopped and self._enabled and self._consecutive_errors < 3

    def deduce_effective_poll_interval(self) -> int:
        """
        Determine effective polling interval:
          - If `poll_interval == 0`: manual / service-only mode.
          - If `snapshot_interval > 0`: never poll faster than `snapshot_interval`.
          - If `snapshot_interval == 0` and a source HA camera entity is set:
            deduce its `snapshot_cache_ttl` or `scan_interval` attribute if present.
        """
        if self.poll_interval <= 0:
            return 0
        eff = self.poll_interval
        if self.snapshot_interval > 0:
            eff = max(eff, self.snapshot_interval)
        elif self.camera_entity and self.hass is not None:
            try:
                st = self.hass.states.get(self.camera_entity)
                if st is not None:
                    cam_ttl = st.attributes.get("snapshot_cache_ttl") or st.attributes.get(
                        "scan_interval"
                    )
                    if isinstance(cam_ttl, (int, float)) and cam_ttl > 0:
                        eff = max(eff, int(cam_ttl))
            except Exception:
                pass
        return eff

    async def _stop_worker_proc(self) -> None:
        proc = self._worker_proc
        self._worker_proc = None
        if proc is None:
            return
        try:
            if proc.returncode is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(struct.pack("!I", 0))
                        await proc.stdin.drain()
                        proc.stdin.close()
                    except Exception:
                        pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
        except Exception:
            pass

    async def _ensure_worker_proc(self) -> asyncio.subprocess.Process:
        if self._worker_proc is not None and self._worker_proc.returncode is None:
            return self._worker_proc

        pkg_root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}:{existing_pp}" if existing_pp else pkg_root
        env["OMP_NUM_THREADS"] = str(self.num_threads)

        self._worker_proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "custom_components.ha_yolo_lite.worker",
            "--daemon",
            "--model",
            self.model_path,
            "--backend",
            self.backend,
            "--threads",
            str(self.num_threads),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        return self._worker_proc

    async def async_set_enabled(self, enabled: bool) -> None:
        if self._enabled == enabled:
            return
        self._enabled = enabled
        if not enabled:
            await self._stop_worker_proc()
            if self._detector is not None:
                self._detector.unload()
                self._detector = None
        self._notify_listeners()

    async def async_start(self) -> None:
        self._stopped = False
        _LOGGER.debug(
            "ha-yolo-lite [%s] starting (camera=%s, url=%s, poll=%ss, model=%s, subprocess=%s)",
            self.name,
            self.camera_entity or "-",
            self.snapshot_url or "-",
            self.poll_interval,
            self.model_path,
            self.subprocess_mode,
        )
        if self.poll_interval > 0:
            self._poll_task = asyncio.create_task(self._poll_loop())
        self._notify_listeners()

    async def async_stop(self) -> None:
        self._stopped = True
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None
        await self._stop_worker_proc()
        if self._detector is not None:
            self._detector.unload()
            self._detector = None
        self._notify_listeners()

    async def _poll_loop(self) -> None:
        # Brief grace delay on startup so source cameras (e.g. P2P proxies) finish initializing
        await asyncio.sleep(5.0)
        while not self._stopped:
            interval = self.deduce_effective_poll_interval()
            if interval <= 0:
                await asyncio.sleep(5.0)
                continue
            if self._enabled:
                await self.async_scan_once()
            await asyncio.sleep(interval)

    async def _fetch_snapshot_bytes(self) -> Optional[bytes]:
        cam_err: Optional[Exception] = None
        # 1. Preferred: read directly from another Home Assistant Camera entity
        if self.camera_entity and self.hass is not None:
            from homeassistant.components.camera import async_get_image

            try:
                image = await async_get_image(self.hass, self.camera_entity, timeout=30)
                if image and image.content:
                    return image.content
                cam_err = RuntimeError("Camera returned empty image")
            except Exception as exc:  # noqa: BLE001
                cam_err = exc

            # Fall back to direct snapshot_url if configured
            if not self.snapshot_url:
                st = self.hass.states.get(self.camera_entity)
                extra = ""
                if st is None:
                    extra = f" (entity '{self.camera_entity}' not found)"
                else:
                    last_err = st.attributes.get("last_error")
                    extra = f" (camera state={st.state}" + (
                        f", last_error={last_err}" if last_err else ""
                    ) + ")"
                raise RuntimeError(f"{cam_err}{extra}") from cam_err

        # 2. Direct HTTP Snapshot URL (or fallback if camera_entity failed)
        if self.snapshot_url:
            if self.hass is not None:
                from homeassistant.helpers.aiohttp_client import async_get_clientsession

                session = async_get_clientsession(self.hass)
                async with session.get(self.snapshot_url, timeout=30) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Snapshot URL returned HTTP {resp.status}")
                    return await resp.read()
            else:
                import urllib.request

                loop = asyncio.get_running_loop()

                def _get() -> bytes:
                    with urllib.request.urlopen(self.snapshot_url, timeout=30) as r:
                        return r.read()

                return await loop.run_in_executor(None, _get)

        raise RuntimeError("Neither camera_entity nor snapshot_url is configured")

    async def _run_inference_subprocess(self, jpeg_bytes: bytes) -> DetectionResult:
        """
        Send a frame to the single persistent, pre-allocated worker process over
        stdin/stdout length-prefixed framing (no respawn overhead, flat RSS).
        """
        proc = await self._ensure_worker_proc()
        assert proc.stdin is not None and proc.stdout is not None

        meta_bytes = json.dumps(
            {
                "classes": sorted(self.target_class_ids),
                "confidence": self.confidence,
                "iou": self.iou_threshold,
                "roi": self.roi_spec,
                "roi_mode": self.roi_mode,
            }
        ).encode("utf-8")

        try:
            proc.stdin.write(struct.pack("!I", len(meta_bytes)))
            proc.stdin.write(meta_bytes)
            proc.stdin.write(struct.pack("!I", len(jpeg_bytes)))
            proc.stdin.write(jpeg_bytes)
            await asyncio.wait_for(proc.stdin.drain(), timeout=10.0)

            hdr = await asyncio.wait_for(proc.stdout.readexactly(4), timeout=30.0)
            (resp_len,) = struct.unpack("!I", hdr)
            resp_raw = await asyncio.wait_for(
                proc.stdout.readexactly(resp_len), timeout=30.0
            )
        except Exception as exc:
            stderr_msg = ""
            if proc.stderr is not None:
                try:
                    stderr_msg = (
                        await asyncio.wait_for(proc.stderr.read(2048), timeout=0.5)
                    ).decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            await self._stop_worker_proc()
            raise RuntimeError(
                f"Persistent YOLO worker error: {stderr_msg or exc}"
            ) from exc

        data = json.loads(resp_raw.decode("utf-8"))
        if "error" in data:
            raise RuntimeError(data["error"])

        dets = [
            Detection(
                class_id=int(d["class_id"]),
                class_name=str(d["class"]),
                confidence=float(d["confidence"]),
                x1=float(d["bbox_norm"][0]),
                y1=float(d["bbox_norm"][1]),
                x2=float(d["bbox_norm"][2]),
                y2=float(d["bbox_norm"][3]),
            )
            for d in data.get("detections", [])
        ]
        return DetectionResult(
            detections=dets,
            inference_ms=float(data.get("inference_ms", 0.0)),
            rss_mb=float(data.get("rss_mb", 0.0)),
            orig_width=int(data.get("orig_width", 0)),
            orig_height=int(data.get("orig_height", 0)),
        )

    async def _run_inference_in_process(self, jpeg_bytes: bytes) -> DetectionResult:
        if self._detector is None:
            self._detector = YoloLiteDetector(
                model_path=self.model_path,
                backend=self.backend,
                num_threads=self.num_threads,
            )
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            self._detector.detect_bytes,
            jpeg_bytes,
            self.target_class_ids,
            self.confidence,
            self.iou_threshold,
            self.roi_spec,
            self.roi_mode,
        )

    async def async_scan_once(self) -> Optional[DetectionResult]:
        """Fetch one snapshot and run YOLO detection."""
        if not self._enabled or self._stopped:
            _LOGGER.debug(
                "ha-yolo-lite [%s] scan skipped (enabled=%s, stopped=%s)",
                self.name,
                self._enabled,
                self._stopped,
            )
            return None

        async with self._scan_lock:
            try:
                _LOGGER.debug(
                    "ha-yolo-lite [%s] fetching snapshot (camera=%s, url=%s)",
                    self.name,
                    self.camera_entity or "-",
                    self.snapshot_url or "-",
                )
                jpeg_bytes = await self._fetch_snapshot_bytes()
                if not jpeg_bytes:
                    raise RuntimeError("Empty snapshot received")
                self.last_raw_jpeg = jpeg_bytes
                _LOGGER.debug(
                    "ha-yolo-lite [%s] fetched %d bytes; running inference (subprocess=%s)",
                    self.name,
                    len(jpeg_bytes),
                    self.subprocess_mode,
                )

                if self.subprocess_mode:
                    result = await self._run_inference_subprocess(jpeg_bytes)
                else:
                    result = await self._run_inference_in_process(jpeg_bytes)

                self.last_result = result
                self.last_scan_epoch = time.time()
                self.last_error = ""
                self._consecutive_errors = 0
                _LOGGER.debug(
                    "ha-yolo-lite [%s] scan OK: %d detections in %.1f ms (RSS=%.1f MB)",
                    self.name,
                    len(result.detections),
                    result.inference_ms,
                    result.rss_mb,
                )

                if self.annotate_image:
                    if result.detections:
                        loop = asyncio.get_running_loop()
                        roi_obj = parse_roi(self.roi_spec)
                        self.last_annotated_jpeg = await loop.run_in_executor(
                            None, annotate_jpeg, jpeg_bytes, result.detections, roi_obj
                        )
                    else:
                        # Zero-copy passthrough when no target objects are detected
                        self.last_annotated_jpeg = jpeg_bytes

                self._notify_listeners()
                return result
            except Exception as exc:
                prev_error = self.last_error
                err_msg = str(exc)
                self._consecutive_errors += 1
                self.last_error = err_msg
                if self._consecutive_errors == 1 or err_msg != prev_error:
                    _LOGGER.warning("ha-yolo-lite [%s] scan error: %s", self.name, err_msg)
                else:
                    _LOGGER.debug("ha-yolo-lite [%s] scan error: %s", self.name, err_msg)
                self._notify_listeners()
                return None
