"""Manual Scan Trigger Button entity for ha-yolo-lite."""
from __future__ import annotations

import logging

from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .coordinator import AsyncYoloCoordinator

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    coordinator: AsyncYoloCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        [YoloScanNowButton(coordinator, entry.entry_id)],
        update_before_add=False,
    )


class YoloScanNowButton(ButtonEntity):
    """Button entity to manually fetch a snapshot and run YOLO detection."""

    _attr_icon = "mdi:radar"

    def __init__(self, coordinator: AsyncYoloCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_name = f"{coordinator.name} Scan Now"
        self._attr_unique_id = f"{entry_id}_scan_now"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry_id)},
            name=coordinator.name,
            manufacturer="YOLO Lite (CPU)",
            model=f"YOLOv8/v11 ({coordinator.backend})",
        )

    async def async_press(self) -> None:
        """Fetch a fresh snapshot and run YOLO object detection immediately."""
        _LOGGER.debug("ha-yolo-lite [%s] Scan Now button pressed", self._coordinator.name)
        await self._coordinator.async_scan_once()
