"""
Interactive Home Assistant Sidebar Panel (WebComponent + HTTP API) for drawing
an Area of Interest (rectangle or polygon) directly on the live camera feed.
Zero frontend build step — pure vanilla HTML5 Canvas WebComponent.
"""
from __future__ import annotations

import logging
from typing import Any

from aiohttp import web
from homeassistant.components.http import HomeAssistantView
from homeassistant.core import HomeAssistant

from .const import CONF_ROI, CONF_ROI_MODE, DOMAIN, ROI_MODE_CHOICES
from .coordinator import AsyncYoloCoordinator
from .roi import parse_roi

_LOGGER = logging.getLogger(__name__)

PANEL_JS = r"""
class HaYoloLiteRoiPanel extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._entries = [];
    this._selectedId = "";
    this._drawMode = "rect"; // "rect" or "poly"
    this._roiMode = "filter";
    this._rect = null;       // {x1, y1, x2, y2} normalized 0..1
    this._poly = [];         // [{x, y}, ...] normalized 0..1
    this._dragging = false;
    this._dragStart = null;
    this._img = null;
    this._autoTimer = null;
    this._rendered = false;
  }

  set hass(hass) {
    this._hass = hass;
    if (!this._rendered) {
      this._render();
      this._rendered = true;
      this._loadEntries();
    }
  }

  disconnectedCallback() {
    if (this._autoTimer) {
      clearInterval(this._autoTimer);
      this._autoTimer = null;
    }
  }

  _render() {
    this.shadowRoot.innerHTML = `
      <style>
        :host { display: block; padding: 16px; font-family: var(--paper-font-body1_-_font-family, sans-serif); color: var(--primary-text-color); background: var(--primary-background-color); min-height: 100vh; box-sizing: border-box; }
        .card { max-width: 1000px; margin: 0 auto; background: var(--card-background-color, #1c1c1c); border-radius: 12px; padding: 16px; box-shadow: 0 2px 10px rgba(0,0,0,0.2); }
        h2 { margin: 0 0 12px 0; font-size: 20px; }
        .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
        select, button, input[type="text"] { padding: 8px 12px; border-radius: 6px; border: 1px solid var(--divider-color, #444); background: var(--secondary-background-color, #2a2a2a); color: var(--primary-text-color, #fff); font-size: 14px; }
        button { cursor: pointer; font-weight: 500; }
        button.primary { background: var(--primary-color, #03a9f4); color: #fff; border: none; }
        button.active { outline: 2px solid var(--primary-color, #03a9f4); }
        .canvas-wrap { position: relative; width: 100%; background: #000; border-radius: 8px; overflow: hidden; user-select: none; }
        canvas { display: block; width: 100%; height: auto; cursor: crosshair; }
        .footer { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 12px; }
        .roi-input { flex: 1; min-width: 240px; font-family: monospace; }
        .status { font-size: 13px; color: var(--secondary-text-color, #aaa); margin-top: 8px; }
      </style>
      <div class="card">
        <h2>YOLO Lite — Area of Interest (ROI) Editor</h2>
        <div class="toolbar">
          <select id="entrySelect"></select>
          <button id="btnRect" class="active">Draw Rectangle</button>
          <button id="btnPoly">Draw Polygon</button>
          <button id="btnClear">Clear (Full Frame)</button>
          <select id="roiModeSelect">
            <option value="filter">ROI Mode: Filter detections</option>
            <option value="crop">ROI Mode: Crop before inference</option>
          </select>
          <button id="btnRefresh">Refresh Snapshot</button>
          <label style="display:flex;align-items:center;gap:4px;font-size:13px;">
            <input type="checkbox" id="chkAuto" /> Live (3s)
          </label>
        </div>
        <div class="canvas-wrap">
          <canvas id="roiCanvas" width="960" height="540"></canvas>
        </div>
        <div class="footer">
          <input id="roiText" class="roi-input" type="text" placeholder="Full frame (drag on image to draw rectangle)" />
          <button id="btnSave" class="primary">Save ROI to Home Assistant</button>
        </div>
        <div id="status" class="status">Drag on the camera image to draw a rectangle, or switch to Polygon mode and click corners.</div>
        <hr style="border:none;border-top:1px solid var(--divider-color,#333);margin:16px 0;" />
        <div class="toolbar">
          <strong style="font-size:14px;">Custom NCNN Model:</strong>
          <label style="font-size:13px;">.param <input id="fileParam" type="file" accept=".param" /></label>
          <label style="font-size:13px;">.bin <input id="fileBin" type="file" accept=".bin" /></label>
          <label style="font-size:13px;">Input Size <input id="modelImgsz" type="number" value="640" min="160" max="1280" step="32" style="width:72px;padding:6px;border-radius:6px;border:1px solid var(--divider-color,#444);background:var(--secondary-background-color,#2a2a2a);color:var(--primary-text-color,#fff);" /></label>
          <button id="btnUploadModel" class="primary">Upload &amp; Hot-Swap Model</button>
          <button id="btnResetModel">Reset Default</button>
        </div>
        <div id="modelStatus" class="status">Upload any YOLOv8/v11 NCNN model (.param + .bin) to hot-swap the sidecar immediately.</div>
      </div>
    `;

    const $ = (id) => this.shadowRoot.getElementById(id);
    this._canvas = $("roiCanvas");
    this._ctx = this._canvas.getContext("2d");

    $("entrySelect").addEventListener("change", (e) => {
      this._selectedId = e.target.value;
      this._loadSelectedEntryState();
      this._refreshSnapshot();
    });
    $("btnRect").addEventListener("click", () => {
      this._drawMode = "rect";
      this._poly = [];
      $("btnRect").classList.add("active");
      $("btnPoly").classList.remove("active");
      this._redraw();
    });
    $("btnPoly").addEventListener("click", () => {
      this._drawMode = "poly";
      this._rect = null;
      this._poly = [];
      $("btnPoly").classList.add("active");
      $("btnRect").classList.remove("active");
      this._redraw();
    });
    $("btnClear").addEventListener("click", () => {
      this._rect = null;
      this._poly = [];
      $("roiText").value = "";
      this._redraw();
    });
    $("roiModeSelect").addEventListener("change", (e) => {
      this._roiMode = e.target.value;
    });
    $("btnRefresh").addEventListener("click", () => this._refreshSnapshot());
    $("chkAuto").addEventListener("change", (e) => {
      if (this._autoTimer) { clearInterval(this._autoTimer); this._autoTimer = null; }
      if (e.target.checked) {
        this._autoTimer = setInterval(() => this._refreshSnapshot(), 3000);
      }
    });
    $("btnSave").addEventListener("click", () => this._saveRoi());
    $("btnUploadModel").addEventListener("click", () => this._uploadModel());
    $("btnResetModel").addEventListener("click", () => this._resetModel());

    this._canvas.addEventListener("pointerdown", (e) => this._onPointerDown(e));
    this._canvas.addEventListener("pointermove", (e) => this._onPointerMove(e));
    this._canvas.addEventListener("pointerup", (e) => this._onPointerUp(e));
  }

  _setStatus(msg) {
    this.shadowRoot.getElementById("status").textContent = msg;
  }

  async _loadEntries() {
    try {
      const entries = await this._hass.callApi("GET", "ha_yolo_lite/entries");
      this._entries = entries || [];
      const sel = this.shadowRoot.getElementById("entrySelect");
      sel.innerHTML = "";
      if (!this._entries.length) {
        this._setStatus("No ha-yolo-lite entries configured yet.");
        return;
      }
      for (const item of this._entries) {
        const opt = document.createElement("option");
        opt.value = item.entry_id;
        opt.textContent = item.name;
        sel.appendChild(opt);
      }
      this._selectedId = this._entries[0].entry_id;
      this._loadSelectedEntryState();
      await this._refreshSnapshot();
    } catch (err) {
      this._setStatus("Failed to load ha-yolo-lite entries: " + err);
    }
  }

  _loadSelectedEntryState() {
    const item = this._entries.find((e) => e.entry_id === this._selectedId);
    if (!item) return;
    const roi = (item.roi || "").trim();
    this._roiMode = item.roi_mode || "filter";
    this.shadowRoot.getElementById("roiModeSelect").value = this._roiMode;
    this.shadowRoot.getElementById("roiText").value = roi;
    this._rect = null;
    this._poly = [];
    if (roi.includes(";")) {
      this._drawMode = "poly";
      this._poly = roi.split(";").map((p) => {
        const [x, y] = p.split(",").map(Number);
        return { x, y };
      }).filter((p) => !isNaN(p.x) && !isNaN(p.y));
    } else if (roi) {
      const nums = roi.split(",").map(Number);
      if (nums.length === 4 && nums.every((n) => !isNaN(n))) {
        this._drawMode = "rect";
        this._rect = { x1: nums[0], y1: nums[1], x2: nums[2], y2: nums[3] };
      }
    }
    this._redraw();
  }

  async _refreshSnapshot() {
    if (!this._selectedId) return;
    try {
      this._setStatus("Fetching live snapshot...");
      const token = this._hass.auth.data.access_token;
      const resp = await fetch(`/api/ha_yolo_lite/snapshot/${this._selectedId}?t=${Date.now()}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        this._img = img;
        this._canvas.width = img.naturalWidth || 960;
        this._canvas.height = img.naturalHeight || 540;
        this._redraw();
        this._setStatus(`Loaded ${this._canvas.width}x${this._canvas.height} snapshot. Drag to select Area of Interest.`);
      };
      img.src = url;
    } catch (err) {
      this._setStatus("Snapshot fetch failed: " + err.message);
    }
  }

  _canvasNormCoords(e) {
    const r = this._canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    const y = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
    return { x, y };
  }

  _onPointerDown(e) {
    const pt = this._canvasNormCoords(e);
    if (this._drawMode === "rect") {
      this._dragging = true;
      this._dragStart = pt;
      this._rect = { x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
      this._redraw();
    } else {
      this._poly.push(pt);
      this._syncText();
      this._redraw();
    }
  }

  _onPointerMove(e) {
    if (!this._dragging || this._drawMode !== "rect") return;
    const pt = this._canvasNormCoords(e);
    this._rect = {
      x1: Math.min(this._dragStart.x, pt.x),
      y1: Math.min(this._dragStart.y, pt.y),
      x2: Math.max(this._dragStart.x, pt.x),
      y2: Math.max(this._dragStart.y, pt.y),
    };
    this._syncText();
    this._redraw();
  }

  _onPointerUp() {
    if (this._dragging) {
      this._dragging = false;
      this._syncText();
      this._redraw();
    }
  }

  _syncText() {
    const inp = this.shadowRoot.getElementById("roiText");
    if (this._drawMode === "rect" && this._rect) {
      const r = this._rect;
      inp.value = `${r.x1.toFixed(3)}, ${r.y1.toFixed(3)}, ${r.x2.toFixed(3)}, ${r.y2.toFixed(3)}`;
    } else if (this._drawMode === "poly" && this._poly.length >= 3) {
      inp.value = this._poly.map((p) => `${p.x.toFixed(3)},${p.y.toFixed(3)}`).join("; ");
    }
  }

  _redraw() {
    const ctx = this._ctx;
    const w = this._canvas.width;
    const h = this._canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (this._img) {
      ctx.drawImage(this._img, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#111";
      ctx.fillRect(0, 0, w, h);
    }

    ctx.lineWidth = Math.max(2, Math.round(w / 320));
    ctx.strokeStyle = "#00e5ff";
    ctx.fillStyle = "rgba(0, 229, 255, 0.18)";

    if (this._drawMode === "rect" && this._rect) {
      const rx = this._rect.x1 * w;
      const ry = this._rect.y1 * h;
      const rw = (this._rect.x2 - this._rect.x1) * w;
      const rh = (this._rect.y2 - this._rect.y1) * h;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
    } else if (this._poly.length > 0) {
      ctx.beginPath();
      this._poly.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p.x * w, p.y * h);
        else ctx.lineTo(p.x * w, p.y * h);
      });
      if (this._poly.length >= 3) {
        ctx.closePath();
        ctx.fill();
      }
      ctx.stroke();
      ctx.fillStyle = "#ffeb3b";
      for (const p of this._poly) {
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  async _saveRoi() {
    if (!this._selectedId) return;
    const roi = this.shadowRoot.getElementById("roiText").value.trim();
    try {
      await this._hass.callApi("POST", `ha_yolo_lite/roi/${this._selectedId}`, {
        roi,
        roi_mode: this._roiMode,
      });
      this._setStatus(`Saved ROI (${roi || "full frame"}, mode=${this._roiMode}) to Home Assistant!`);
    } catch (err) {
      this._setStatus("Failed to save ROI: " + (err.message || JSON.stringify(err)));
    }
  }

  _setModelStatus(msg) {
    this.shadowRoot.getElementById("modelStatus").textContent = msg;
  }

  async _uploadModel() {
    if (!this._selectedId) return;
    const paramFile = this.shadowRoot.getElementById("fileParam").files[0];
    const binFile = this.shadowRoot.getElementById("fileBin").files[0];
    const imgsz = this.shadowRoot.getElementById("modelImgsz").value || "640";
    if (!paramFile || !binFile) {
      this._setModelStatus("Please select both a .param file and a .bin file.");
      return;
    }
    const fd = new FormData();
    fd.append("param", paramFile, paramFile.name);
    fd.append("bin", binFile, binFile.name);
    fd.append("input_size", imgsz);
    this._setModelStatus("Uploading & hot-swapping model on sidecar...");
    try {
      const resp = await this._hass.fetchWithAuth(
        `/api/ha_yolo_lite/model/${this._selectedId}`,
        { method: "POST", body: fd }
      );
      const txt = await resp.text();
      if (!resp.ok) {
        this._setModelStatus(`Upload failed (HTTP ${resp.status}): ${txt}`);
        return;
      }
      const data = JSON.parse(txt);
      this._setModelStatus(`Active model updated: ${data.model} (imgsz=${data.input_size}, RSS=${data.rss_mb} MB)`);
    } catch (err) {
      this._setModelStatus("Upload error: " + (err.message || err));
    }
  }

  async _resetModel() {
    if (!this._selectedId) return;
    this._setModelStatus("Resetting sidecar to bundled default model...");
    try {
      const resp = await this._hass.fetchWithAuth(
        `/api/ha_yolo_lite/model/${this._selectedId}`,
        { method: "DELETE" }
      );
      const txt = await resp.text();
      if (!resp.ok) {
        this._setModelStatus(`Reset failed (HTTP ${resp.status}): ${txt}`);
        return;
      }
      const data = JSON.parse(txt);
      this._setModelStatus(`Restored default model: ${data.model} (RSS=${data.rss_mb} MB)`);
    } catch (err) {
      this._setModelStatus("Reset error: " + (err.message || err));
    }
  }
}

if (!customElements.get("ha-yolo-lite-roi-panel")) {
  customElements.define("ha-yolo-lite-roi-panel", HaYoloLiteRoiPanel);
}
"""


class HaYoloPanelJsView(HomeAssistantView):
    """Serves the vanilla ES module WebComponent for the Home Assistant sidebar panel."""

    url = "/api/ha_yolo_lite/roi_panel.js"
    name = "api:ha_yolo_lite:roi_panel_js"
    requires_auth = False

    async def get(self, request: web.Request) -> web.Response:
        return web.Response(
            text=PANEL_JS,
            content_type="application/javascript",
            headers={"Cache-Control": "no-store"},
        )


class HaYoloEntriesView(HomeAssistantView):
    """GET /api/ha_yolo_lite/entries — list configured detectors for the ROI editor."""

    url = "/api/ha_yolo_lite/entries"
    name = "api:ha_yolo_lite:entries"
    requires_auth = True

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass

    async def get(self, request: web.Request) -> web.Response:
        items: list[dict[str, Any]] = []
        for entry_id, coord in self.hass.data.get(DOMAIN, {}).items():
            if not isinstance(coord, AsyncYoloCoordinator):
                continue
            items.append(
                {
                    "entry_id": entry_id,
                    "name": coord.name,
                    "roi": coord.roi_spec,
                    "roi_mode": coord.roi_mode,
                    "camera_entity": coord.camera_entity,
                }
            )
        return self.json(items)


class HaYoloSnapshotView(HomeAssistantView):
    """GET /api/ha_yolo_lite/snapshot/{entry_id} — fetch live snapshot for canvas drawing."""

    url = "/api/ha_yolo_lite/snapshot/{entry_id}"
    name = "api:ha_yolo_lite:snapshot"
    requires_auth = True

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass

    async def get(self, request: web.Request, entry_id: str) -> web.Response:
        coord = self.hass.data.get(DOMAIN, {}).get(entry_id)
        if not isinstance(coord, AsyncYoloCoordinator):
            return web.Response(status=404, text="Detector entry not found")
        try:
            jpeg = await coord._fetch_snapshot_bytes()
            if not jpeg:
                return web.Response(status=503, text="Empty snapshot")
            return web.Response(
                body=jpeg,
                content_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
        except Exception as exc:
            return web.Response(status=502, text=f"Snapshot error: {exc}")


class HaYoloSaveRoiView(HomeAssistantView):
    """POST /api/ha_yolo_lite/roi/{entry_id} — validate and persist drawn ROI to HA."""

    url = "/api/ha_yolo_lite/roi/{entry_id}"
    name = "api:ha_yolo_lite:save_roi"
    requires_auth = True

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass

    async def post(self, request: web.Request, entry_id: str) -> web.Response:
        coord = self.hass.data.get(DOMAIN, {}).get(entry_id)
        if not isinstance(coord, AsyncYoloCoordinator):
            return web.Response(status=404, text="Detector entry not found")

        try:
            body = await request.json()
        except Exception:
            return web.Response(status=400, text="Invalid JSON body")

        roi_str = str(body.get("roi", "")).strip()
        roi_mode = str(body.get("roi_mode", coord.roi_mode)).strip()
        if roi_mode not in ROI_MODE_CHOICES:
            return web.Response(status=400, text="Invalid roi_mode")

        try:
            parse_roi(roi_str)
        except ValueError as exc:
            return web.Response(status=400, text=str(exc))

        coord.roi_spec = roi_str
        coord.roi_mode = roi_mode

        entry = self.hass.config_entries.async_get_entry(entry_id)
        if entry is not None:
            new_options = {**entry.options, CONF_ROI: roi_str, CONF_ROI_MODE: roi_mode}
            self.hass.config_entries.async_update_entry(entry, options=new_options)

        return self.json({"status": "saved", "roi": roi_str, "roi_mode": roi_mode})


class HaYoloModelUploadView(HomeAssistantView):
    """Proxies custom NCNN model (.param + .bin) upload & reset to the YOLO sidecar."""

    url = "/api/ha_yolo_lite/model/{entry_id}"
    name = "api:ha_yolo_lite:model_upload"
    requires_auth = True

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass

    async def post(self, request: web.Request, entry_id: str) -> web.Response:
        coord = self.hass.data.get(DOMAIN, {}).get(entry_id)
        if not isinstance(coord, AsyncYoloCoordinator):
            return web.Response(status=404, text="Entry not found")

        from aiohttp import FormData
        from homeassistant.helpers.aiohttp_client import async_get_clientsession

        reader = await request.multipart()
        form = FormData()
        has_param = False
        has_bin = False
        while True:
            part = await reader.next()
            if part is None:
                break
            data = await part.read(decode=False)
            if part.name == "param":
                form.add_field("param", data, filename=part.filename or "model.ncnn.param")
                has_param = True
            elif part.name == "bin":
                form.add_field("bin", data, filename=part.filename or "model.ncnn.bin")
                has_bin = True
            elif part.name == "input_size":
                form.add_field("input_size", data.decode("utf-8", errors="ignore").strip())

        if not has_param or not has_bin:
            return web.Response(status=400, text="Both 'param' and 'bin' files are required")

        session = async_get_clientsession(self.hass)
        async with session.post(f"{coord.sidecar_url}/model", data=form, timeout=60) as resp:
            txt = await resp.text()
            return web.Response(status=resp.status, text=txt, content_type="application/json")

    async def delete(self, request: web.Request, entry_id: str) -> web.Response:
        coord = self.hass.data.get(DOMAIN, {}).get(entry_id)
        if not isinstance(coord, AsyncYoloCoordinator):
            return web.Response(status=404, text="Entry not found")

        from homeassistant.helpers.aiohttp_client import async_get_clientsession

        session = async_get_clientsession(self.hass)
        async with session.delete(f"{coord.sidecar_url}/model", timeout=30) as resp:
            txt = await resp.text()
            return web.Response(status=resp.status, text=txt, content_type="application/json")


async def async_register_roi_panel(hass: HomeAssistant) -> None:
    """Register the HTTP views and native Home Assistant sidebar panel (once)."""
    hass.http.register_view(HaYoloPanelJsView())
    hass.http.register_view(HaYoloEntriesView(hass))
    hass.http.register_view(HaYoloSnapshotView(hass))
    hass.http.register_view(HaYoloSaveRoiView(hass))
    hass.http.register_view(HaYoloModelUploadView(hass))

    try:
        from homeassistant.components import panel_custom

        await panel_custom.async_register_panel(
            hass,
            webcomponent_name="ha-yolo-lite-roi-panel",
            frontend_url_path="ha-yolo-lite-roi",
            sidebar_title="YOLO ROI",
            sidebar_icon="mdi:vector-rectangle",
            module_url="/api/ha_yolo_lite/roi_panel.js",
            require_admin=True,
        )
    except Exception as exc:
        _LOGGER.debug("Could not register YOLO ROI sidebar panel: %s", exc)
