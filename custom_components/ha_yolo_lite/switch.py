"""Switch entity to enable or pause YOLO detection polling."""
from __future__ import annotations

from typing import Any, Callable

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .coordinator import AsyncYoloCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    coordinator: AsyncYoloCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        [YoloEnableSwitch(coordinator, entry.entry_id)],
        update_before_add=False,
    )


class YoloEnableSwitch(SwitchEntity):
    _attr_should_poll = False
    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:eye-check"

    def __init__(self, coordinator: AsyncYoloCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_name = f"{coordinator.name} Detection Enabled"
        self._attr_unique_id = f"{entry_id}_detection_enabled"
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
    def is_on(self) -> bool:
        return self._coordinator.is_enabled

    async def async_turn_on(self, **kwargs: Any) -> None:
        await self._coordinator.async_set_enabled(True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        await self._coordinator.async_set_enabled(False)
