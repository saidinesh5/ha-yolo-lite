"""Config Flow & Options Flow Wizard for ha-yolo-lite."""
from __future__ import annotations

import os
from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback
from homeassistant.data_entry_flow import FlowResult
from homeassistant.helpers import selector

from .const import (
    BACKEND_AUTO,
    BACKEND_CHOICES,
    CONF_ANNOTATE_IMAGE,
    CONF_CAMERA_ENTITY,
    CONF_CLASSES,
    CONF_CONFIDENCE,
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
    DOMAIN,
    ROI_MODE_CHOICES,
    SELECTABLE_CLASSES,
)
from .roi import parse_roi


def _build_schema(defaults: dict[str, Any]) -> vol.Schema:
    return vol.Schema(
        {
            vol.Required(
                CONF_NAME, default=defaults.get(CONF_NAME, DEFAULT_NAME)
            ): str,
            vol.Optional(
                CONF_CAMERA_ENTITY,
                default=defaults.get(CONF_CAMERA_ENTITY, ""),
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="camera")
            ),
            vol.Optional(
                CONF_SNAPSHOT_URL,
                default=defaults.get(CONF_SNAPSHOT_URL, ""),
            ): str,
            vol.Optional(
                CONF_SNAPSHOT_INTERVAL,
                default=int(
                    defaults.get(CONF_SNAPSHOT_INTERVAL, DEFAULT_SNAPSHOT_INTERVAL)
                ),
            ): vol.All(int, vol.Range(min=0, max=3600)),
            vol.Required(
                CONF_POLL_INTERVAL,
                default=int(defaults.get(CONF_POLL_INTERVAL, DEFAULT_POLL_INTERVAL)),
            ): vol.All(int, vol.Range(min=0, max=3600)),
            vol.Required(
                CONF_MODEL_PATH,
                default=defaults.get(CONF_MODEL_PATH, DEFAULT_MODEL_PATH),
            ): str,
            vol.Required(
                CONF_RUNTIME_BACKEND,
                default=defaults.get(CONF_RUNTIME_BACKEND, BACKEND_AUTO),
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=BACKEND_CHOICES,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(
                CONF_NUM_THREADS,
                default=int(defaults.get(CONF_NUM_THREADS, DEFAULT_NUM_THREADS)),
            ): vol.All(int, vol.Range(min=1, max=8)),
            vol.Required(
                CONF_CLASSES,
                default=defaults.get(CONF_CLASSES, DEFAULT_TARGET_CLASSES),
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=SELECTABLE_CLASSES,
                    multiple=True,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(
                CONF_CONFIDENCE,
                default=float(defaults.get(CONF_CONFIDENCE, DEFAULT_CONFIDENCE)),
            ): vol.All(vol.Coerce(float), vol.Range(min=0.05, max=0.99)),
            vol.Required(
                CONF_IOU_THRESHOLD,
                default=float(defaults.get(CONF_IOU_THRESHOLD, DEFAULT_IOU_THRESHOLD)),
            ): vol.All(vol.Coerce(float), vol.Range(min=0.05, max=0.95)),
            vol.Optional(
                CONF_ROI, default=defaults.get(CONF_ROI, DEFAULT_ROI)
            ): str,
            vol.Required(
                CONF_ROI_MODE,
                default=defaults.get(CONF_ROI_MODE, DEFAULT_ROI_MODE),
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=ROI_MODE_CHOICES,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(
                CONF_SUBPROCESS_MODE,
                default=bool(
                    defaults.get(CONF_SUBPROCESS_MODE, DEFAULT_SUBPROCESS_MODE)
                ),
            ): bool,
            vol.Required(
                CONF_ANNOTATE_IMAGE,
                default=bool(
                    defaults.get(CONF_ANNOTATE_IMAGE, DEFAULT_ANNOTATE_IMAGE)
                ),
            ): bool,
        }
    )


def _validate_input(user_input: dict[str, Any]) -> dict[str, str]:
    errors: dict[str, str] = {}
    cam = str(user_input.get(CONF_CAMERA_ENTITY, "")).strip()
    url = str(user_input.get(CONF_SNAPSHOT_URL, "")).strip()
    if not cam and not url:
        errors["base"] = "missing_source"
    try:
        parse_roi(user_input.get(CONF_ROI, ""))
    except ValueError:
        errors[CONF_ROI] = "invalid_roi"
    model_path = str(user_input.get(CONF_MODEL_PATH, "")).strip()
    if not model_path or not os.path.exists(model_path):
        errors[CONF_MODEL_PATH] = "model_not_found"
    return errors


class HaYoloLiteConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Setup Wizard for YOLO Lite Object Detection."""

    VERSION = 1

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> HaYoloLiteOptionsFlow:
        return HaYoloLiteOptionsFlow(config_entry)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            errors = _validate_input(user_input)
            if not errors:
                return self.async_create_entry(
                    title=user_input[CONF_NAME], data=user_input
                )

        return self.async_show_form(
            step_id="user",
            data_schema=_build_schema(user_input or {}),
            errors=errors,
        )


class HaYoloLiteOptionsFlow(config_entries.OptionsFlow):
    """Options Wizard for ha-yolo-lite."""

    def __init__(self, config_entry: config_entries.ConfigEntry) -> None:
        self._entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        errors: dict[str, str] = {}
        merged = {**self._entry.data, **self._entry.options}
        if user_input is not None:
            errors = _validate_input(user_input)
            if not errors:
                return self.async_create_entry(title="", data=user_input)
            merged.update(user_input)

        return self.async_show_form(
            step_id="init",
            data_schema=_build_schema(merged),
            errors=errors,
        )
