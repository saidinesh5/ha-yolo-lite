"""
Ultra-lightweight YOLOv8 / YOLOv11 CPU inference engine for Home Assistant.

Supports:
  - LiteRT / TFLite (ai-edge-litert / tflite-runtime) for .tflite models (INT8, UINT8, FP16, FP32)
  - ONNX Runtime (onnxruntime) for .onnx models (CPUExecutionProvider, minimal arena)
  - Zero OpenCV / zero PyTorch / zero Ultralytics dependencies (uses PIL + NumPy only)
  - Automatic YOLOv8/v11 output layout detection: (1, 84, N), (1, N, 84), and (1, N, 6)
  - Vectorized per-class NMS and normalized Area of Interest (ROI) crop or filter
"""
from dataclasses import asdict, dataclass
import io
import os
import resource
import time
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from .const import (
    BACKEND_AUTO,
    BACKEND_ONNX,
    BACKEND_TFLITE,
    COCO_CLASSES,
    PERSON_CLASS_IDS,
    ROI_MODE_CROP,
    ROI_MODE_FILTER,
    VEHICLE_CLASS_IDS,
)
from .roi import FULL_FRAME_ROI, RegionOfInterest, parse_roi


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float  # normalized 0..1
    y1: float
    x2: float
    y2: float

    def to_dict(self, orig_w: int = 0, orig_h: int = 0) -> dict[str, Any]:
        d: dict[str, Any] = {
            "class_id": self.class_id,
            "class": self.class_name,
            "confidence": round(self.confidence, 3),
            "bbox_norm": [
                round(self.x1, 4),
                round(self.y1, 4),
                round(self.x2, 4),
                round(self.y2, 4),
            ],
        }
        if orig_w > 0 and orig_h > 0:
            d["bbox_px"] = [
                int(self.x1 * orig_w),
                int(self.y1 * orig_h),
                int(self.x2 * orig_w),
                int(self.y2 * orig_h),
            ]
        return d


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
            "detections": [
                d.to_dict(self.orig_width, self.orig_height) for d in self.detections
            ],
            "counts_by_class": self.counts_by_class,
            "person_detected": self.person_detected,
            "vehicle_detected": self.vehicle_detected,
            "inference_ms": round(self.inference_ms, 1),
            "rss_mb": round(self.rss_mb, 2),
            "orig_width": self.orig_width,
            "orig_height": self.orig_height,
        }


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    # Fallback: ru_maxrss (KB on Linux, bytes on macOS)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024.0


def _nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Pure-NumPy Non-Maximum Suppression on [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / union
        order = order[1:][iou <= iou_thresh]
    return keep


def parse_yolo_output(
    raw_output: np.ndarray,
    input_w: int,
    input_h: int,
    target_class_ids: set[int],
    confidence_threshold: float = 0.40,
    iou_threshold: float = 0.45,
    roi: Optional[RegionOfInterest] = None,
    crop_rect: Optional[tuple[float, float, float, float]] = None,
) -> list[Detection]:
    """
    Parse raw YOLOv8 / YOLOv11 output tensor into filtered, NMS-deduplicated Detection objects.
    Supports:
      - (1, 4+C, N) e.g. (1, 84, 8400) or (1, 84, 2100)
      - (1, N, 4+C) e.g. (1, 8400, 84)
      - (1, N, 6) post-NMS export [x1, y1, x2, y2, score, class_id]
    """
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    is_post_nms = arr.shape[1] == 6 and arr.shape[0] != 6
    if is_post_nms:
        boxes_xyxy = arr[:, :4]
        scores = arr[:, 4]
        class_ids = arr[:, 5].astype(np.int32)
        mask = scores >= confidence_threshold
        if target_class_ids:
            mask &= np.isin(class_ids, list(target_class_ids))
        boxes_xyxy = boxes_xyxy[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]
        if boxes_xyxy.size == 0:
            return []
        if float(np.max(boxes_xyxy)) > 2.0:
            boxes_xyxy = boxes_xyxy.copy()
            boxes_xyxy[:, [0, 2]] /= float(input_w)
            boxes_xyxy[:, [1, 3]] /= float(input_h)
    else:
        # Standard YOLOv8/v11: (4+C, N) -> transpose to (N, 4+C)
        if (arr.shape[0] == 84 and arr.shape[1] != 84) or (
            arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128
        ):
            preds = arr.T
        else:
            preds = arr

        if preds.shape[1] < 5:
            return []

        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(preds)), class_ids]

        mask = scores >= confidence_threshold
        if target_class_ids:
            mask &= np.isin(class_ids, list(target_class_ids))

        if not np.any(mask):
            return []

        boxes_cxcywh = preds[mask, :4]
        scores = scores[mask]
        class_ids = class_ids[mask]

        # Convert cx, cy, w, h -> x1, y1, x2, y2
        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        bw = boxes_cxcywh[:, 2]
        bh = boxes_cxcywh[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5

        if float(np.max(boxes_cxcywh)) > 2.0:
            x1 = x1 / float(input_w)
            x2 = x2 / float(input_w)
            y1 = y1 / float(input_h)
            y2 = y2 / float(input_h)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    boxes_xyxy = np.clip(boxes_xyxy, 0.0, 1.0)

    # Map cropped coordinates back to full-frame normalized [0..1] space if cropped
    if crop_rect is not None:
        rx1, ry1, rx2, ry2 = crop_rect
        rw = rx2 - rx1
        rh = ry2 - ry1
        boxes_xyxy = boxes_xyxy.copy()
        boxes_xyxy[:, 0] = rx1 + boxes_xyxy[:, 0] * rw
        boxes_xyxy[:, 2] = rx1 + boxes_xyxy[:, 2] * rw
        boxes_xyxy[:, 1] = ry1 + boxes_xyxy[:, 1] * rh
        boxes_xyxy[:, 3] = ry1 + boxes_xyxy[:, 3] * rh

    # Per-class NMS
    final_dets: list[Detection] = []
    roi_obj = roi or FULL_FRAME_ROI
    for cid in np.unique(class_ids):
        cls_mask = class_ids == cid
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = scores[cls_mask]
        keep = _nms_indices(cls_boxes, cls_scores, iou_threshold)
        cid_int = int(cid)
        cname = COCO_CLASSES.get(cid_int, f"class_{cid_int}")
        for idx in keep:
            bx1, by1, bx2, by2 = (float(v) for v in cls_boxes[idx])
            if not roi_obj.contains_box(bx1, by1, bx2, by2):
                continue
            final_dets.append(
                Detection(
                    class_id=cid_int,
                    class_name=cname,
                    confidence=float(cls_scores[idx]),
                    x1=bx1,
                    y1=by1,
                    x2=bx2,
                    y2=by2,
                )
            )

    final_dets.sort(key=lambda d: d.confidence, reverse=True)
    return final_dets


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


class YoloLiteDetector:
    """
    Lightweight CPU YOLOv8/v11 detector backed by TFLite (LiteRT) or ONNX Runtime.
    """

    def __init__(
        self,
        model_path: str,
        backend: str = BACKEND_AUTO,
        num_threads: int = 2,
    ) -> None:
        self.model_path = model_path
        self.num_threads = max(1, int(num_threads))
        self.backend = self._resolve_backend(model_path, backend)

        self._interpreter: Any = None
        self._onnx_session: Any = None
        self._in_details: dict[str, Any] = {}
        self._out_details: dict[str, Any] = {}
        self._input_h: int = 640
        self._input_w: int = 640
        self._is_nchw: bool = False
        self._input_name: str = ""
        self._input_dtype: Any = np.float32
        # Pre-allocated reusable buffers to prevent per-frame heap churn & RAM fragmentation
        self._float_buf: Optional[np.ndarray] = None
        self._input_buf: Optional[np.ndarray] = None

    def _allocate_reusable_buffers(self) -> None:
        self._float_buf = np.empty((self._input_h, self._input_w, 3), dtype=np.float32)
        if self._is_nchw:
            shape = (1, 3, self._input_h, self._input_w)
        else:
            shape = (1, self._input_h, self._input_w, 3)
        self._input_buf = np.empty(shape, dtype=self._input_dtype)

    @staticmethod
    def _resolve_backend(model_path: str, backend: str) -> str:
        if backend in (BACKEND_TFLITE, BACKEND_ONNX):
            return backend
        ext = os.path.splitext(model_path.lower())[1]
        if ext == ".onnx":
            return BACKEND_ONNX
        return BACKEND_TFLITE

    def load(self) -> None:
        """Load the model into memory (called lazily on first inference)."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")

        if self.backend == BACKEND_TFLITE:
            self._load_tflite()
        else:
            self._load_onnx()
        self._allocate_reusable_buffers()

    def _load_tflite(self) -> None:
        interpreter_cls = None
        try:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore

            interpreter_cls = Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter  # type: ignore

                interpreter_cls = Interpreter
            except ImportError as exc:
                raise ImportError(
                    "Neither 'ai-edge-litert' nor 'tflite-runtime' is installed"
                ) from exc

        interp = interpreter_cls(model_path=self.model_path, num_threads=self.num_threads)
        interp.allocate_tensors()
        self._interpreter = interp
        self._in_details = interp.get_input_details()[0]
        self._out_details = interp.get_output_details()[0]

        shape = self._in_details["shape"]
        if len(shape) == 4 and shape[1] == 3 and shape[3] != 3:
            self._is_nchw = True
            self._input_h, self._input_w = int(shape[2]), int(shape[3])
        else:
            self._is_nchw = False
            self._input_h, self._input_w = int(shape[1]), int(shape[2])
        self._input_dtype = self._in_details["dtype"]

    def _load_onnx(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise ImportError("'onnxruntime' is not installed") from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False  # keeps RSS tightly bounded!

        sess = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._onnx_session = sess
        inp = sess.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and shape[1] == 3:
            self._is_nchw = True
            self._input_h = int(shape[2]) if isinstance(shape[2], int) else 640
            self._input_w = int(shape[3]) if isinstance(shape[3], int) else 640
        else:
            self._is_nchw = False
            self._input_h = int(shape[1]) if isinstance(shape[1], int) else 640
            self._input_w = int(shape[2]) if isinstance(shape[2], int) else 640
        self._input_dtype = np.float16 if "float16" in str(inp.type) else np.float32

    def unload(self) -> None:
        self._interpreter = None
        self._onnx_session = None
        self._float_buf = None
        self._input_buf = None

    def _preprocess(
        self,
        jpeg_bytes: bytes,
        roi: RegionOfInterest,
        roi_mode: str,
    ) -> tuple[np.ndarray, int, int, Optional[tuple[float, float, float, float]]]:
        if self._float_buf is None or self._input_buf is None:
            self._allocate_reusable_buffers()
        assert self._float_buf is not None and self._input_buf is not None

        crop_rect: Optional[tuple[float, float, float, float]] = None
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            orig_w, orig_h = img.size

            if roi_mode == ROI_MODE_CROP and not roi.is_full_frame:
                rx1, ry1, rx2, ry2 = roi.bounding_rect()
                crop_rect = (rx1, ry1, rx2, ry2)
                px_box = (
                    int(rx1 * orig_w),
                    int(ry1 * orig_h),
                    max(1, int(rx2 * orig_w)),
                    max(1, int(ry2 * orig_h)),
                )
                work = img.crop(px_box).convert("RGB")
            else:
                # libjpeg DCT downscale decoding cuts 1080p decode RAM by ~4x
                try:
                    img.draft("RGB", (self._input_w * 2, self._input_h * 2))
                except Exception:
                    pass
                work = img.convert("RGB")

            resized = work.resize(
                (self._input_w, self._input_h), Image.Resampling.BILINEAR
            )
            # Copy uint8 pixels into pre-allocated float32 buffer and normalize in-place
            np.copyto(self._float_buf, np.asarray(resized, dtype=np.uint8), casting="unsafe")
            self._float_buf *= (1.0 / 255.0)

        src = np.transpose(self._float_buf, (2, 0, 1)) if self._is_nchw else self._float_buf

        if self.backend == BACKEND_TFLITE:
            in_scale, in_zero = self._in_details.get("quantization", (0.0, 0))
            if self._input_dtype == np.int8 and in_scale:
                self._float_buf *= (1.0 / in_scale)
                self._float_buf += in_zero
                np.clip(self._float_buf, -128.0, 127.0, out=self._float_buf)
                np.rint(self._float_buf, out=self._float_buf)
                np.copyto(self._input_buf[0], src, casting="unsafe")
            elif self._input_dtype == np.uint8 and in_scale:
                self._float_buf *= (1.0 / in_scale)
                self._float_buf += in_zero
                np.clip(self._float_buf, 0.0, 255.0, out=self._float_buf)
                np.rint(self._float_buf, out=self._float_buf)
                np.copyto(self._input_buf[0], src, casting="unsafe")
            else:
                np.copyto(self._input_buf[0], src, casting="unsafe")
        else:
            np.copyto(self._input_buf[0], src, casting="unsafe")

        return self._input_buf, orig_w, orig_h, crop_rect

    def detect_bytes(
        self,
        jpeg_bytes: bytes,
        target_class_ids: set[int],
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        roi_spec: str = "",
        roi_mode: str = ROI_MODE_FILTER,
    ) -> DetectionResult:
        if self._interpreter is None and self._onnx_session is None:
            self.load()

        roi = parse_roi(roi_spec)
        t0 = time.perf_counter()
        inp_tensor, orig_w, orig_h, crop_rect = self._preprocess(jpeg_bytes, roi, roi_mode)

        if self.backend == BACKEND_TFLITE:
            self._interpreter.set_tensor(self._in_details["index"], inp_tensor)
            self._interpreter.invoke()
            raw_out = self._interpreter.get_tensor(self._out_details["index"])
            out_scale, out_zero = self._out_details.get("quantization", (0.0, 0))
            if self._out_details["dtype"] in (np.int8, np.uint8) and out_scale:
                raw_out = (raw_out.astype(np.float32) - out_zero) * out_scale
        else:
            raw_out = self._onnx_session.run(None, {self._input_name: inp_tensor})[0]

        detections = parse_yolo_output(
            raw_output=raw_out,
            input_w=self._input_w,
            input_h=self._input_h,
            target_class_ids=target_class_ids,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            roi=roi,
            crop_rect=crop_rect,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            detections=detections,
            inference_ms=elapsed_ms,
            rss_mb=get_process_rss_mb(),
            orig_width=orig_w,
            orig_height=orig_h,
        )
