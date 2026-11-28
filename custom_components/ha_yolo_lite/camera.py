"""Annotated Detection Preview Camera entity for ha-yolo-lite."""
from __future__ import annotations

from typing import Callable

from homeassistant.components.camera import Camera
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .coordinator import AsyncYoloCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    coordinator: AsyncYoloCoordinator = hass.data[DOMAIN][entry.entry_id]
    if coordinator.annotate_image:
        async_add_entities(
            [YoloAnnotatedCamera(coordinator, entry.entry_id)],
            update_before_add=False,
        )


class YoloAnnotatedCamera(Camera):
    """Serves the last annotated detection JPEG (ROI + bounding boxes) from RAM."""

    _attr_should_poll = False

    def __init__(self, coordinator: AsyncYoloCoordinator, entry_id: str) -> None:
        super().__init__()
        self._coordinator = coordinator
        self._attr_name = f"{coordinator.name} Annotated"
        self._attr_unique_id = f"{entry_id}_annotated_camera"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry_id)},
            name=coordinator.name,
            manufacturer="YOLO Lite (CPU)",
            model=f"YOLOv8/v11 ({coordinator.backend})",
        )
        self._unsub: Callable[[], None] | None = None

    async def async_added_to_hass(self) -> None:
        self._unsub = self._coordinator.register_state_listener(
            self.async_write_ha_state
        )

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    @property
    def available(self) -> bool:
        return self._coordinator.is_available

    async def async_camera_image(
        self, width: int | None = None, height: int | None = None
    ) -> bytes | None:
        if self._coordinator.last_annotated_jpeg is not None:
            return self._coordinator.last_annotated_jpeg
        if self._coordinator.last_raw_jpeg is not None:
            return self._coordinator.last_raw_jpeg
        try:
            return await self._coordinator._fetch_snapshot_bytes()
        except Exception:
            return None
