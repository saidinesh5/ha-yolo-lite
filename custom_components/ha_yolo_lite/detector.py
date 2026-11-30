"""
Lightweight detection data types and PIL JPEG annotation helper for ha-yolo-lite.
All neural network inference runs in the Debian-slim YOLO sidecar container.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any, Optional

from PIL import Image, ImageDraw

from .const import PERSON_CLASS_IDS, VEHICLE_CLASS_IDS
from .roi import RegionOfInterest


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float  # normalized 0..1
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox_norm": [
                round(self.x1, 4),
                round(self.y1, 4),
                round(self.x2, 4),
                round(self.y2, 4),
            ],
        }


@dataclass
class DetectionResult:
    detections: list[Detection]
    inference_ms: float
    rss_mb: float
    orig_width: int
    orig_height: int

    @property
    def person_detected(self) -> bool:
        return any(d.class_id in PERSON_CLASS_IDS for d in self.detections)

    @property
    def vehicle_detected(self) -> bool:
        return any(d.class_id in VEHICLE_CLASS_IDS for d in self.detections)

    @property
    def counts_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "detections": [d.to_dict() for d in self.detections],
            "counts_by_class": self.counts_by_class,
            "person_detected": self.person_detected,
            "vehicle_detected": self.vehicle_detected,
            "inference_ms": round(self.inference_ms, 2),
            "rss_mb": round(self.rss_mb, 2),
            "orig_width": self.orig_width,
            "orig_height": self.orig_height,
        }


def annotate_jpeg(
    jpeg_bytes: bytes,
    detections: list[Detection],
    roi: Optional[RegionOfInterest] = None,
    quality: int = 80,
) -> bytes:
    """Draw ROI boundary and detection bounding boxes + labels onto JPEG bytes using PIL."""
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        draw = ImageDraw.Draw(rgb)

        if roi is not None and not roi.is_full_frame:
            pts_px = [(int(px * w), int(py * h)) for px, py in roi.points]
            if len(pts_px) >= 3:
                draw.polygon(pts_px, outline=(0, 220, 255), width=2)

        for det in detections:
            x1, y1 = int(det.x1 * w), int(det.y1 * h)
            x2, y2 = int(det.x2 * w), int(det.y2 * h)
            color = (0, 255, 80) if det.class_id in PERSON_CLASS_IDS else (255, 180, 0)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{det.class_name} {det.confidence:.0%}"
            text_y = max(0, y1 - 14)
            draw.rectangle(
                [x1, text_y, min(w, x1 + len(label) * 7 + 6), text_y + 14],
                fill=color,
            )
            draw.text((x1 + 3, text_y + 1), label, fill=(0, 0, 0))

        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=quality, optimize=False)
        return out.getvalue()
