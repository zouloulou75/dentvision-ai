"""Shared YOLO helpers: configuration, device choice, weights, Ultralytics data file.

Ultralytics is imported only by :func:`load_yolo_class`, so everything else
works (and is tested) without it.
"""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = (
    "experiment_name",
    "run_name",
    "model",
    "weights_dir",
    "dataset_config",
    "dataset_dir",
    "project",
    "train",
    "augment",
    "smoke",
    "evaluation",
    "mlflow",
)
# Changes no real acquisition produces: they alter the anatomy, so they are refused.
FORBIDDEN_AUGMENTATIONS = ("flipud", "mosaic", "mixup", "copy_paste")
FRACTIONS = (
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "translate",
    "scale",
    "flipud",
    "fliplr",
    "mosaic",
    "mixup",
    "copy_paste",
)
MAX_ROTATION_DEGREES = 10


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    path: Path,
    experiments: Path | None = None,
    experiment: str | None = None,
    root: Path = Path("."),
) -> dict[str, Any]:
    """Load the baseline config, apply an experiment, add the class list, validate."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if experiment:
        spec = yaml.safe_load(Path(experiments).read_text(encoding="utf-8"))[
            "experiments"
        ]
        if experiment not in spec:
            raise KeyError(f"unknown experiment {experiment!r}; known: {sorted(spec)}")
        override = {k: v for k, v in spec[experiment].items() if k != "role"}
        config = deep_merge(config, override)
        config["run_name"] = experiment
    if "classes" not in config:
        dataset = yaml.safe_load(
            (root / config["dataset_config"]).read_text(encoding="utf-8")
        )
        config["classes"] = dataset["classes"]
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Raise ValueError on missing keys, impossible values or unsafe augmentation."""
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"missing configuration keys: {missing}")
    train, augment, smoke = config["train"], config["augment"], config["smoke"]
    if train["imgsz"] % 32 or train["imgsz"] < 32:
        raise ValueError("train.imgsz must be a positive multiple of 32")
    if smoke["imgsz"] % 32 or smoke["imgsz"] < 32:
        raise ValueError("smoke.imgsz must be a positive multiple of 32")
    if train["epochs"] < 1:
        raise ValueError("train.epochs must be at least 1")
    if not 1 <= smoke["epochs"] <= 2:
        raise ValueError("smoke.epochs must be 1 or 2 (technical check only)")
    if train["patience"] < 0:
        raise ValueError("train.patience must be >= 0")
    if type(train["seed"]) is not int:
        raise ValueError("train.seed must be an integer")
    if train["batch"] != -1 and train["batch"] < 1:
        raise ValueError("train.batch must be >= 1, or -1 for automatic")
    if train["workers"] < 0:
        raise ValueError("train.workers must be >= 0")
    for name in FRACTIONS:
        if not 0 <= augment.get(name, 0) <= 1:
            raise ValueError(f"augment.{name} must be between 0 and 1")
    if not 0 <= augment.get("degrees", 0) <= MAX_ROTATION_DEGREES:
        raise ValueError(
            f"augment.degrees must be between 0 and {MAX_ROTATION_DEGREES}"
        )
    unsafe = [name for name in FORBIDDEN_AUGMENTATIONS if augment.get(name, 0)]
    if unsafe:
        raise ValueError(f"anatomically unsafe augmentation enabled: {unsafe}")


def resolve_device(requested: str | int, cuda_available: bool) -> str:
    """``auto``: first GPU if CUDA works, else CPU. A GPU without CUDA is an error."""
    requested = str(requested)
    if requested == "auto":
        return "0" if cuda_available else "cpu"
    if requested != "cpu" and not cuda_available:
        raise RuntimeError(f"device {requested!r} requested but CUDA is not available")
    return requested


def resolve_weights(config: dict[str, Any], root: Path = Path(".")) -> str:
    """Local weights path; the bare name only when downloads are explicitly allowed."""
    path = root / config["weights_dir"] / config["model"]
    if path.is_file():
        return str(path)
    if config.get("allow_weights_download"):
        return config["model"]  # Ultralytics fetches it
    raise FileNotFoundError(
        f"{path} not found and allow_weights_download is false: place the weights "
        "there, or allow the download once their licence is accepted"
    )


def write_data_yaml(
    dataset_dir: Path, classes: list[str], val_partition: str = "dev"
) -> Path:
    """Write the Ultralytics data file (absolute path) next to the dataset."""
    data = {
        "path": str(Path(dataset_dir).resolve()),
        "train": "images/train",
        "val": f"images/{val_partition}",
        "names": dict(enumerate(classes)),
    }
    path = Path(dataset_dir) / f"data_{val_partition}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def load_yolo_class() -> Any:
    """Import ``ultralytics.YOLO``; explains how to install it when missing."""
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "ultralytics is not installed: pip install -e '.[remote]' "
            "(see docs/11-REMOTE-GPU-TRAINING.md)"
        ) from error
    # MlflowTracker already logs every run; Ultralytics' own MLflow callback opens a
    # second run, which DagsHub rejects (INVALID_PARAMETER_VALUE)
    ultralytics.settings.update({"mlflow": False})
    return ultralytics.YOLO
