"""Binary sensor entities for ha-yolo-lite (Person, Vehicle, Any Target)."""
from __future__ import annotations

from typing import Callable

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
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
    entities = [
        YoloBinarySensor(
            coordinator,
            entry.entry_id,
            kind="person",
            label="Person Detected",
            device_class=BinarySensorDeviceClass.OCCUPANCY,
            icon="mdi:walk",
        ),
        YoloBinarySensor(
            coordinator,
            entry.entry_id,
            kind="vehicle",
            label="Vehicle Detected",
            device_class=BinarySensorDeviceClass.MOTION,
            icon="mdi:car",
        ),
        YoloBinarySensor(
            coordinator,
            entry.entry_id,
            kind="any",
            label="Target Detected",
            device_class=BinarySensorDeviceClass.MOTION,
            icon="mdi:radar",
        ),
    ]
    async_add_entities(entities, update_before_add=False)


class YoloBinarySensor(BinarySensorEntity):
    _attr_should_poll = False

    def __init__(
        self,
        coordinator: AsyncYoloCoordinator,
        entry_id: str,
        kind: str,
        label: str,
        device_class: BinarySensorDeviceClass,
        icon: str,
    ) -> None:
        self._coordinator = coordinator
        self._kind = kind
        self._attr_name = f"{coordinator.name} {label}"
        self._attr_unique_id = f"{entry_id}_{kind}_detected"
        self._attr_device_class = device_class
        self._attr_icon = icon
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

    @property
    def is_on(self) -> bool:
        res = self._coordinator.last_result
        if res is None:
            return False
        if self._kind == "person":
            return res.person_detected
        if self._kind == "vehicle":
            return res.vehicle_detected
        return len(res.detections) > 0
