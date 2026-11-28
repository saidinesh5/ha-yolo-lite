"""
Persistent, pre-allocated subprocess worker for ha-yolo-lite.

Loads the YOLOv8/v11 TFLite/ONNX model and pre-allocates its tensor buffers ONCE,
then serves unlimited inference frames over stdin/stdout length-prefixed framing
with flat RSS (~20-35 MB), zero per-poll spawn/reload overhead, and zero heap
fragmentation in Home Assistant's main process.
"""
import argparse
import json
import struct
import sys
from typing import BinaryIO, Optional

from .detector import YoloLiteDetector


def _read_exact(stream: BinaryIO, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _write_frame(stream: BinaryIO, payload: bytes) -> None:
    stream.write(struct.pack("!I", len(payload)))
    stream.write(payload)
    stream.flush()


def run_daemon_loop(
    detector: YoloLiteDetector,
    in_stream: BinaryIO,
    out_stream: BinaryIO,
) -> int:
    """
    Persistent binary framing protocol:
      Request:  [4B BE meta_len][meta_json][4B BE img_len][jpeg_bytes]
                (meta_len == 0 or EOF -> clean shutdown)
      Response: [4B BE resp_len][resp_json]
    """
    while True:
        hdr = _read_exact(in_stream, 4)
        if hdr is None:
            return 0
        (meta_len,) = struct.unpack("!I", hdr)
        if meta_len == 0:
            return 0

        meta_raw = _read_exact(in_stream, meta_len)
        if meta_raw is None:
            return 0

        img_hdr = _read_exact(in_stream, 4)
        if img_hdr is None:
            return 0
        (img_len,) = struct.unpack("!I", img_hdr)
        jpeg_bytes = _read_exact(in_stream, img_len) if img_len > 0 else b""
        if jpeg_bytes is None:
            return 0

        try:
            meta = json.loads(meta_raw.decode("utf-8"))
            target_ids = {int(c) for c in meta.get("classes", [0, 1, 2, 3, 5, 7])}
            res = detector.detect_bytes(
                jpeg_bytes=jpeg_bytes,
                target_class_ids=target_ids,
                confidence_threshold=float(meta.get("confidence", 0.40)),
                iou_threshold=float(meta.get("iou", 0.45)),
                roi_spec=str(meta.get("roi", "")),
                roi_mode=str(meta.get("roi_mode", "filter")),
            )
            payload = json.dumps(res.to_dict()).encode("utf-8")
        except Exception as exc:
            payload = json.dumps({"error": str(exc)}).encode("utf-8")

        _write_frame(out_stream, payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="ha-yolo-lite worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--daemon", action="store_true", help="Run persistent framing loop")
    parser.add_argument("--classes", default="0,1,2,3,5,7")
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--roi", default="")
    parser.add_argument("--roi-mode", default="filter")
    args = parser.parse_args()

    detector = YoloLiteDetector(
        model_path=args.model,
        backend=args.backend,
        num_threads=args.threads,
    )
    detector.load()

    if args.daemon:
        return run_daemon_loop(detector, sys.stdin.buffer, sys.stdout.buffer)

    jpeg_bytes = sys.stdin.buffer.read()
    if not jpeg_bytes:
        print(json.dumps({"error": "empty image on stdin"}))
        return 1

    target_ids = {
        int(c.strip()) for c in args.classes.split(",") if c.strip().isdigit()
    }
    try:
        res = detector.detect_bytes(
            jpeg_bytes=jpeg_bytes,
            target_class_ids=target_ids,
            confidence_threshold=args.confidence,
            iou_threshold=args.iou,
            roi_spec=args.roi,
            roi_mode=args.roi_mode,
        )
        print(json.dumps(res.to_dict()))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
