"""Synthetic DENTEX-like training data shared by several test modules.

No real radiograph: 30 smooth random images with planted traps (see
``build_split_root``).
"""

import csv
import io
import zipfile

import numpy as np
from PIL import Image, ImageEnhance

CLASSES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]
PREFIX = "training_data/quadrant-enumeration-disease/xrays/"


def smooth_image(seed):
    rng = np.random.default_rng(seed)
    small = (rng.random((6, 12)) * 255).astype("uint8")
    return (
        Image.fromarray(small)
        .resize((96, 48), Image.Resampling.BILINEAR)
        .convert("RGB")
    )


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def brighter(image):
    return ImageEnhance.Brightness(image).enhance(1.05)


def labels_for(index):
    classes = ["Caries"]
    if index % 3 == 0:
        classes.append("Impacted")
    if index % 4 == 0:
        classes.append("Deep Caries")
    if index in (1, 5, 9, 13, 17, 21):
        classes.append("Periapical Lesion")
    return classes


def build_split_root(tmp_path):
    images = {f"train_{i}.png": png(smooth_image(i)) for i in range(28)}
    images["train_28.png"] = images["train_0.png"]
    images["train_29.png"] = png(brighter(smooth_image(1)))
    raw = tmp_path / "data/raw/dentex"
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / "training_data.zip", "w") as archive:
        archive.writestr(
            "training_data/quadrant/xrays/train_0.png", png(smooth_image(99))
        )
        for name, data in images.items():
            archive.writestr(PREFIX + name, data)
    with zipfile.ZipFile(raw / "validation_data.zip", "w") as archive:
        archive.writestr(
            "validation_data/xrays/val_0.png", png(brighter(smooth_image(2)))
        )
        archive.writestr("validation_data/xrays/val_1.png", png(smooth_image(500)))
    with zipfile.ZipFile(raw / "test_data.zip", "w") as archive:
        archive.writestr("disease/input/test_0.png", images["train_3.png"])
        archive.writestr("disease/input/test_1.png", png(smooth_image(600)))
    (raw / "train.json").write_text("{}", encoding="utf-8")
    yolo = tmp_path / "data/processed/yolo_train"
    (yolo / "labels").mkdir(parents=True)
    rows, annotation_id = [], 0
    for i in range(30):
        name = f"train_{i}.png"
        label_file = f"labels/train_{i}.txt"
        lines = []
        for c in labels_for(0 if i == 28 else 1 if i == 29 else i):
            annotation_id += 1
            lines.append(f"{CLASSES.index(c)} 0.5 0.5 0.1 0.1")
            rows.append(
                [
                    annotation_id,
                    i,
                    name,
                    label_file,
                    len(lines),
                    CLASSES.index(c),
                    c,
                    11,
                ]
            )
        (yolo / label_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (yolo / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "annotation_id",
                "image_id",
                "file_name",
                "label_file",
                "line",
                "class_id",
                "class_name",
                "fdi_tooth",
            ]
        )
        writer.writerows(rows)
    config = {
        "classes": CLASSES,
        "training": {
            "archive": "data/raw/dentex/training_data.zip",
            "images_prefix": PREFIX,
            "annotations": "data/raw/dentex/train.json",
            "yolo_dir": "data/processed/yolo_train",
        },
        "leakage_references": {
            "validation": "data/raw/dentex/validation_data.zip",
            "test": "data/raw/dentex/test_data.zip",
        },
        "split": {
            "dev_fraction": 0.2,
            "seed": 42,
            "min_images_per_class": 1,
            "output_dir": "data/splits",
        },
        "near_duplicates": {
            "method": "dhash",
            "hash_size": 16,
            "max_hamming": 12,
            "workers": 1,
        },
    }
    return tmp_path, config, len(rows)
