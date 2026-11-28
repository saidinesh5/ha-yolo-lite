"""Config Flow & Options Flow Wizard for ha-yolo-lite."""
from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.components.file_upload import process_uploaded_file
from homeassistant.core import HomeAssistant, callback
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
    CONF_MODEL_FILE,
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
    cam_default = str(defaults.get(CONF_CAMERA_ENTITY, "") or "").strip()
    cam_key = (
        vol.Optional(CONF_CAMERA_ENTITY, description={"suggested_value": cam_default})
        if cam_default
        else vol.Optional(CONF_CAMERA_ENTITY)
    )
    return vol.Schema(
        {
            vol.Required(
                CONF_NAME, default=defaults.get(CONF_NAME, DEFAULT_NAME)
            ): str,
            cam_key: selector.EntitySelector(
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
            vol.Optional(CONF_MODEL_FILE): selector.FileSelector(
                selector.FileSelectorConfig(accept=".tflite,.onnx")
            ),
            vol.Optional(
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


_LOGGER = logging.getLogger(__name__)
_ALLOWED_MODEL_EXTS = {".tflite", ".onnx"}


def _save_uploaded_model(hass: HomeAssistant, file_id: str) -> str:
    """Copy an uploaded .tflite/.onnx file into <HA_CONFIG>/www/models/."""
    with process_uploaded_file(hass, file_id) as uploaded_path:
        safe_name = Path(uploaded_path.name).name
        ext = Path(safe_name).suffix.lower()
        if ext not in _ALLOWED_MODEL_EXTS:
            raise ValueError(f"Unsupported model extension: {ext}")
        models_dir = Path(hass.config.path("www", "models"))
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / safe_name
        shutil.copy2(uploaded_path, dest)
        return str(dest)


def _validate_input(user_input: dict[str, Any]) -> dict[str, str]:
    errors: dict[str, str] = {}
    cam = str(user_input.get(CONF_CAMERA_ENTITY, "") or "").strip()
    url = str(user_input.get(CONF_SNAPSHOT_URL, "") or "").strip()
    if not cam and not url:
        errors["base"] = "missing_source"
    try:
        parse_roi(user_input.get(CONF_ROI, ""))
    except ValueError:
        errors[CONF_ROI] = "invalid_roi"
    model_path = str(user_input.get(CONF_MODEL_PATH, "") or "").strip()
    if not model_path or not os.path.exists(model_path):
        errors[CONF_MODEL_PATH] = "model_not_found"
    return errors


async def _prepare_and_validate(
    hass: HomeAssistant, user_input: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    cleaned = dict(user_input)
    uploaded_id = cleaned.pop(CONF_MODEL_FILE, None)
    errors: dict[str, str] = {}

    if uploaded_id:
        try:
            saved_path = await hass.async_add_executor_job(
                _save_uploaded_model, hass, str(uploaded_id)
            )
            cleaned[CONF_MODEL_PATH] = saved_path
        except ValueError:
            errors[CONF_MODEL_FILE] = "invalid_model_file"
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error("Failed to save uploaded YOLO model: %s", exc)
            errors[CONF_MODEL_FILE] = "upload_failed"

    if not errors:
        errors = _validate_input(cleaned)
    return cleaned, errors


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
        defaults: dict[str, Any] = {}
        if user_input is not None:
            cleaned, errors = await _prepare_and_validate(self.hass, user_input)
            defaults = cleaned
            if not errors:
                return self.async_create_entry(
                    title=cleaned[CONF_NAME], data=cleaned
                )

        return self.async_show_form(
            step_id="user",
            data_schema=_build_schema(defaults),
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
            cleaned, errors = await _prepare_and_validate(self.hass, user_input)
            if not errors:
                return self.async_create_entry(title="", data=cleaned)
            merged.update(cleaned)

        return self.async_show_form(
            step_id="init",
            data_schema=_build_schema(merged),
            errors=errors,
        )
