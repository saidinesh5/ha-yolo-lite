"""Async Coordinator for ha-yolo-lite object detection (remote Docker sidecar)."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Optional
from urllib.parse import urlencode

from .const import (
    CLASS_NAME_TO_ID,
    CONF_ANNOTATE_IMAGE,
    CONF_CAMERA_ENTITY,
    CONF_CLASSES,
    CONF_CONFIDENCE,
    CONF_ENABLED,
    CONF_IOU_THRESHOLD,
    CONF_NAME,
    CONF_POLL_INTERVAL,
    CONF_ROI,
    CONF_ROI_MODE,
    CONF_SIDECAR_URL,
    CONF_SNAPSHOT_INTERVAL,
    CONF_SNAPSHOT_URL,
    DEFAULT_ANNOTATE_IMAGE,
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_NAME,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_ROI,
    DEFAULT_ROI_MODE,
    DEFAULT_SIDECAR_URL,
    DEFAULT_SNAPSHOT_INTERVAL,
    DEFAULT_TARGET_CLASSES,
)
from .detector import Detection, DetectionResult, annotate_jpeg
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
    Coordinates snapshot acquisition (from a Home Assistant Camera entity or direct
    HTTP snapshot URL), remote YOLO inference via the Debian-slim Docker sidecar,
    and entity state updates.
    """

    def __init__(self, hass: Any, config: dict[str, Any]) -> None:
        self.hass = hass
        self.config = dict(config)
        self.name: str = str(config.get(CONF_NAME, DEFAULT_NAME)).strip() or DEFAULT_NAME
        self.camera_entity: str = str(config.get(CONF_CAMERA_ENTITY, "") or "").strip()
        self.snapshot_url: str = str(config.get(CONF_SNAPSHOT_URL, "") or "").strip()
        self.snapshot_interval: int = max(
            0, int(config.get(CONF_SNAPSHOT_INTERVAL, DEFAULT_SNAPSHOT_INTERVAL))
        )
        self.poll_interval: int = max(
            0, int(config.get(CONF_POLL_INTERVAL, DEFAULT_POLL_INTERVAL))
        )
        self.sidecar_url: str = (
            str(config.get(CONF_SIDECAR_URL, DEFAULT_SIDECAR_URL) or DEFAULT_SIDECAR_URL)
            .strip()
            .rstrip("/")
        )
        self.target_class_ids: set[int] = resolve_class_ids(config.get(CONF_CLASSES))
        self.confidence: float = float(config.get(CONF_CONFIDENCE, DEFAULT_CONFIDENCE))
        self.iou_threshold: float = float(
            config.get(CONF_IOU_THRESHOLD, DEFAULT_IOU_THRESHOLD)
        )
        self.roi_spec: str = str(config.get(CONF_ROI, DEFAULT_ROI) or "").strip()
        self.roi_mode: str = str(
            config.get(CONF_ROI_MODE, DEFAULT_ROI_MODE) or DEFAULT_ROI_MODE
        ).strip()
        self.annotate_image: bool = bool(
            config.get(CONF_ANNOTATE_IMAGE, DEFAULT_ANNOTATE_IMAGE)
        )
        self._enabled: bool = bool(config.get(CONF_ENABLED, True))

        # Runtime state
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
          - If `poll_interval == 0`: manual / button / service-only mode.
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

    async def async_set_enabled(self, enabled: bool) -> None:
        if self._enabled == enabled:
            return
        self._enabled = enabled
        self._notify_listeners()

    async def async_start(self) -> None:
        self._stopped = False
        _LOGGER.debug(
            "ha-yolo-lite [%s] starting (camera=%s, url=%s, poll=%ss, sidecar=%s)",
            self.name,
            self.camera_entity or "-",
            self.snapshot_url or "-",
            self.poll_interval,
            self.sidecar_url,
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

    async def _run_inference_remote(self, jpeg_bytes: bytes) -> DetectionResult:
        """Send raw JPEG bytes to the Debian-slim YOLO sidecar HTTP server."""
        if not self.sidecar_url:
            raise RuntimeError("Sidecar URL is not configured")

        params = urlencode(
            {
                "classes": ",".join(str(c) for c in sorted(self.target_class_ids)),
                "confidence": f"{self.confidence:.4f}",
                "iou": f"{self.iou_threshold:.4f}",
                "roi": self.roi_spec,
                "roi_mode": self.roi_mode,
            }
        )
        url = f"{self.sidecar_url}/detect?{params}"

        if self.hass is not None:
            from homeassistant.helpers.aiohttp_client import async_get_clientsession

            session = async_get_clientsession(self.hass)
            async with session.post(
                url,
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                timeout=30,
            ) as resp:
                raw_text = await resp.text()
                if resp.status != 200:
                    raise RuntimeError(
                        f"YOLO sidecar HTTP {resp.status}: {raw_text[:200]}"
                    )
                data = json.loads(raw_text)
        else:
            import urllib.request

            loop = asyncio.get_running_loop()

            def _post() -> dict[str, Any]:
                req = urllib.request.Request(
                    url,
                    data=jpeg_bytes,
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read().decode("utf-8"))

            data = await loop.run_in_executor(None, _post)

        if "error" in data:
            raise RuntimeError(f"YOLO sidecar error: {data['error']}")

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

    async def async_scan_once(self) -> Optional[DetectionResult]:
        """Fetch one snapshot and run YOLO detection via the remote sidecar."""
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
                    "ha-yolo-lite [%s] fetched %d bytes; calling sidecar %s",
                    self.name,
                    len(jpeg_bytes),
                    self.sidecar_url,
                )

                result = await self._run_inference_remote(jpeg_bytes)

                self.last_result = result
                self.last_scan_epoch = time.time()
                self.last_error = ""
                self._consecutive_errors = 0
                _LOGGER.debug(
                    "ha-yolo-lite [%s] scan OK: %d detections in %.1f ms (sidecar RSS=%.1f MB)",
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
