"""Constants and COCO class definitions for ha-yolo-lite."""

DOMAIN = "ha_yolo_lite"

# Config keys
CONF_NAME = "name"
CONF_CAMERA_ENTITY = "camera_entity"
CONF_SNAPSHOT_URL = "snapshot_url"
CONF_SNAPSHOT_INTERVAL = "snapshot_interval"
CONF_POLL_INTERVAL = "poll_interval"
CONF_MODEL_FILE = "model_file"
CONF_MODEL_PATH = "model_path"
CONF_RUNTIME_BACKEND = "runtime_backend"
CONF_NUM_THREADS = "num_threads"
CONF_CLASSES = "classes"
CONF_CONFIDENCE = "confidence"
CONF_IOU_THRESHOLD = "iou_threshold"
CONF_ROI = "roi"
CONF_ROI_MODE = "roi_mode"
CONF_SUBPROCESS_MODE = "subprocess_mode"
CONF_ANNOTATE_IMAGE = "annotate_image"
CONF_ENABLED = "enabled"

# Runtime backends
BACKEND_AUTO = "auto"
BACKEND_TFLITE = "tflite"
BACKEND_ONNX = "onnx"
BACKEND_CHOICES = [BACKEND_AUTO, BACKEND_TFLITE, BACKEND_ONNX]

# ROI modes
ROI_MODE_FILTER = "filter"  # Run on full image, keep detections whose bottom-center is inside ROI
ROI_MODE_CROP = "crop"      # Physically crop snapshot to ROI bounding box before YOLO inference
ROI_MODE_CHOICES = [ROI_MODE_FILTER, ROI_MODE_CROP]

# Defaults
DEFAULT_NAME = "YOLO Lite"
DEFAULT_MODEL_PATH = "/config/www/models/yolov8n_int8.tflite"
DEFAULT_POLL_INTERVAL = 15  # seconds (0 = manual / service-only)
DEFAULT_SNAPSHOT_INTERVAL = 0  # 0 = deduce from source HA camera if available
DEFAULT_NUM_THREADS = 2
DEFAULT_CONFIDENCE = 0.40
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_ROI = ""  # empty = full frame (0,0,1,1)
DEFAULT_ROI_MODE = ROI_MODE_FILTER
DEFAULT_SUBPROCESS_MODE = True  # 0 MB idle RAM, <25-50 MB peak RSS during inference
DEFAULT_ANNOTATE_IMAGE = True

# Standard COCO-80 class names (subset + full lookup)
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
}

CLASS_NAME_TO_ID: dict[str, int] = {name: cid for cid, name in COCO_CLASSES.items()}

# Default classes of interest: people and vehicles
PERSON_CLASS_IDS: set[int] = {0}
VEHICLE_CLASS_IDS: set[int] = {1, 2, 3, 5, 7}
DEFAULT_TARGET_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
]

SELECTABLE_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "dog",
    "cat",
    "bird",
    "backpack",
    "suitcase",
]
