"""YOLO detectors behind ``/detect``: weights loading, upload checks, inference.

Weights are read from ``models/yolo/best.pt`` (``DENTVISION_YOLO_WEIGHTS``
overrides the path, which must be trusted: loading weights can execute code).
A second, optional detector numbers the teeth: ``models/yolo_teeth/best.pt``
(``DENTVISION_TEETH_WEIGHTS``). Without it, detections have no tooth number.
A third, optional model tells whether a radiograph looks like the training ones:
``models/vae/vae.pt`` (``DENTVISION_VAE_WEIGHTS``, src/models/vae.py).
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

from src.models import vae
from src.models.yolo_common import load_yolo_class

DEFAULT_WEIGHTS = "models/yolo/best.pt"
DEFAULT_TEETH_WEIGHTS = "models/yolo_teeth/best.pt"
TOOTH_CONFIDENCE = 0.25  # Ultralytics default
TOOTH_MIN_IOU = 0.3  # below, the anomaly is not clearly on that tooth
FORMATS = ("PNG", "JPEG")
MODES = ("L", "RGB", "RGBA")  # 16-bit images would be clipped silently
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 16_000_000  # memory; the largest DENTEX radiograph has 4.7 million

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


def overlap(a: dict[str, float], b: dict[str, float]) -> float:
    """Intersection over union of two boxes."""
    width = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
    height = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
    shared = max(width, 0) * max(height, 0)
    total = a["width"] * a["height"] + b["width"] * b["height"] - shared
    return shared / total if total else 0.0


def on_teeth(
    detections: list[dict[str, Any]], teeth: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop anomalies that touch no tooth; keep all when no tooth was found."""
    if not teeth:
        return detections
    return [d for d in detections if any(overlap(d["box"], t["box"]) for t in teeth)]


def number_teeth(
    detections: list[dict[str, Any]], teeth: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Give each anomaly the FDI number of the tooth it overlaps most, or None."""
    numbered = []
    for detection in detections:
        best = max(
            teeth, key=lambda t: overlap(detection["box"], t["box"]), default=None
        )
        if best and overlap(detection["box"], best["box"]) < TOOTH_MIN_IOU:
            best = None
        tooth = int(best["diagnosis"]) if best else None  # class names are FDI numbers
        numbered.append({**detection, "tooth": tooth})
    return numbered


def load_detector(
    variable: str = "DENTVISION_YOLO_WEIGHTS", default: str = DEFAULT_WEIGHTS
) -> Detector | None:
    """Load the weights; None without a weights file or without Ultralytics."""
    path = Path(os.environ.get(variable) or default)
    if not path.is_file():
        return None
    try:
        yolo_class = load_yolo_class()
    except ModuleNotFoundError as error:
        logger.warning("%s found but not loaded: %s", path, error)
        return None
    return Detector(yolo_class(str(path)))


def load_unusual_detector() -> dict[str, Any] | None:
    """Load the VAE; None without its file or without PyTorch."""
    path = Path(os.environ.get("DENTVISION_VAE_WEIGHTS") or vae.MODEL)
    if not path.is_file():
        return None
    try:
        return vae.load_detector(path)
    except ModuleNotFoundError as error:
        logger.warning("%s found but not loaded: %s", path, error)
        return None
