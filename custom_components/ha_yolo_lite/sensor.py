"""Sensor entities for ha-yolo-lite (Target Count, Inference Time, Worker RSS MB)."""
from __future__ import annotations

from typing import Any, Callable

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfInformation, UnitOfTime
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
    entities: list[SensorEntity] = [
        YoloCountSensor(coordinator, entry.entry_id),
        YoloDiagnosticSensor(
            coordinator,
            entry.entry_id,
            metric="inference_ms",
            label="Inference Time",
            unit=UnitOfTime.MILLISECONDS,
            device_class=SensorDeviceClass.DURATION,
            icon="mdi:timer-outline",
        ),
        YoloDiagnosticSensor(
            coordinator,
            entry.entry_id,
            metric="rss_mb",
            label="Worker Memory (RSS)",
            unit=UnitOfInformation.MEGABYTES,
            device_class=SensorDeviceClass.DATA_SIZE,
            icon="mdi:memory",
        ),
    ]
    async_add_entities(entities, update_before_add=False)


class YoloCountSensor(SensorEntity):
    _attr_should_poll = False
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:counter"

    def __init__(self, coordinator: AsyncYoloCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_name = f"{coordinator.name} Target Count"
        self._attr_unique_id = f"{entry_id}_target_count"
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
    def native_value(self) -> int:
        res = self._coordinator.last_result
        return len(res.detections) if res is not None else 0

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        res = self._coordinator.last_result
        base: dict[str, Any] = {
            "source_camera": self._coordinator.camera_entity or None,
            "snapshot_url": self._coordinator.snapshot_url or None,
            "effective_poll_interval": self._coordinator.deduce_effective_poll_interval(),
            "roi": self._coordinator.roi_spec or "full_frame",
            "roi_mode": self._coordinator.roi_mode,
            "subprocess_mode": self._coordinator.subprocess_mode,
            "model_path": self._coordinator.model_path,
            "last_error": self._coordinator.last_error,
        }
        if res is not None:
            base.update(res.to_dict())
        return base


class YoloDiagnosticSensor(SensorEntity):
    _attr_should_poll = False
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self,
        coordinator: AsyncYoloCoordinator,
        entry_id: str,
        metric: str,
        label: str,
        unit: str,
        device_class: SensorDeviceClass,
        icon: str,
    ) -> None:
        self._coordinator = coordinator
        self._metric = metric
        self._attr_name = f"{coordinator.name} {label}"
        self._attr_unique_id = f"{entry_id}_{metric}"
        self._attr_native_unit_of_measurement = unit
        self._attr_device_class = device_class
        self._attr_icon = icon
        self._attr_suggested_display_precision = 1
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
    def native_value(self) -> float | None:
        res = self._coordinator.last_result
        if res is None:
            return None
        if self._metric == "inference_ms":
            return round(res.inference_ms, 1)
        return round(res.rss_mb, 2)
