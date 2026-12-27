"""YOLO detector behind ``/detect``: weights loading, upload checks, inference.

Weights are read from ``models/yolo/best.pt`` (``DENTVISION_YOLO_WEIGHTS``
overrides the path, which must be trusted: loading weights can execute code).
Radiographs are decoded in memory and never written to disk.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from src.models.yolo_common import load_yolo_class

DEFAULT_WEIGHTS = "models/yolo/best.pt"
FORMATS = ("PNG", "JPEG")
MODES = ("L", "RGB", "RGBA")  # 16-bit images would be clipped silently
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000

logger = logging.getLogger(__name__)

# Kept before Ultralytics is imported: it replaces Image.open with a version that
# tries to pip install pi-heif whenever a file is unreadable.
_open_image = Image.open


def read_radiograph(data: bytes) -> Image.Image:
    """Decode an uploaded PNG or JPEG to RGB; ValueError explains any refusal."""
    try:
        with _open_image(io.BytesIO(data), formats=FORMATS) as image:
            # checked from the header, before any pixel is decoded
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"image larger than {MAX_PIXELS} pixels")
            if image.mode not in MODES:
                raise ValueError(f"unsupported pixel mode {image.mode}: use 8 bits")
            return image.convert("RGB")
    except Image.DecompressionBombError as error:
        raise ValueError(f"image larger than {MAX_PIXELS} pixels") from error
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise ValueError("not a readable PNG or JPEG image") from error


class Detector:
    """Thread-safe wrapper returning plain dictionaries."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._lock = threading.Lock()  # an Ultralytics model is not thread-safe
        self.class_names = list(model.names.values())

    def detect(self, image: Image.Image, min_confidence: float) -> list[dict[str, Any]]:
        """Detections by decreasing confidence, boxes in pixels of ``image``."""
        # the image size used for training is stored in the weights
        size = self.model.overrides.get("imgsz", 640)
        with self._lock:
            result = self.model.predict(
                image, imgsz=size, conf=min_confidence, verbose=False
            )[0]
        detections = []
        for (x1, y1, x2, y2), confidence, class_id in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
        ):
            detections.append(
                {
                    "diagnosis": result.names[int(class_id)],
                    "confidence": confidence,
                    "box": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                }
            )
        return sorted(detections, key=lambda d: d["confidence"], reverse=True)


def load_detector() -> Detector | None:
    """Load the weights; None without a weights file or without Ultralytics."""
    path = Path(os.environ.get("DENTVISION_YOLO_WEIGHTS") or DEFAULT_WEIGHTS)
    if not path.is_file():
        return None
    try:
        yolo_class = load_yolo_class()
    except ModuleNotFoundError as error:
        logger.warning("%s found but /detect is disabled: %s", path, error)
        return None
    return Detector(yolo_class(str(path)))
