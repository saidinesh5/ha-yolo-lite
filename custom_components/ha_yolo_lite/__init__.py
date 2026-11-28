"""Home Assistant integration entry point for ha-yolo-lite."""
from __future__ import annotations

import logging
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant, ServiceCall

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)
PLATFORMS: list[Platform] = [
    Platform.BINARY_SENSOR,
    Platform.SENSOR,
    Platform.CAMERA,
    Platform.SWITCH,
    Platform.BUTTON,
]
_SERVICE_REGISTERED_KEY = "_service_registered"
_PANEL_REGISTERED_KEY = "_panel_registered"


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up ha-yolo-lite from a config entry."""
    from .coordinator import AsyncYoloCoordinator
    from .roi_ui import async_register_roi_panel

    domain_data = hass.data.setdefault(DOMAIN, {})
    merged = {**entry.data, **entry.options}
    coordinator = AsyncYoloCoordinator(hass, merged)
    await coordinator.async_start()

    domain_data[entry.entry_id] = coordinator
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))

    if not domain_data.get(_SERVICE_REGISTERED_KEY):
        async def _handle_scan_now(call: ServiceCall) -> None:
            target_id = call.data.get("entry_id")
            for eid, coord in list(hass.data.get(DOMAIN, {}).items()):
                if not isinstance(coord, AsyncYoloCoordinator):
                    continue
                if target_id and eid != target_id:
                    continue
                if coord.is_enabled:
                    await coord.async_scan_once()

        hass.services.async_register(DOMAIN, "scan_now", _handle_scan_now)
        domain_data[_SERVICE_REGISTERED_KEY] = True

    if not domain_data.get(_PANEL_REGISTERED_KEY):
        await async_register_roi_panel(hass)
        domain_data[_PANEL_REGISTERED_KEY] = True

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def _async_update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    domain_data = hass.data.get(DOMAIN, {})
    coordinator: AsyncYoloCoordinator | None = domain_data.pop(entry.entry_id, None)
    if coordinator is not None:
        await coordinator.async_stop()
    return unload_ok
