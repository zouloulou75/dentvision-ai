"""Synthetic DENTEX-like fixtures: tiny blank images, no real radiographs.

Defects are planted on purpose so the audit has something to find:
- val_0.png: 2 annotations, one with bbox/polygon outside the image
- val_1.png: real size 41x20 but listed as 40x20, no annotations
- val_2.png: listed in the JSON, absent from the archive
- val_extra.png: in the archive, absent from the JSON
- a Jupyter checkpoint copy of val_0.png (junk + duplicate)
- annotation 3 points to a non-existent image (orphan)
- test_0.json: 2 valid labels (one outside the image), 2 malformed labels
- test_1.png: image without a label file

The optional training fixture copies DENTEX's real traps: two subsets reuse the
name train_0.png, and train_1.png is byte-identical to val_0.png.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image


def png_bytes(
    width: int, height: int, colour: tuple[int, int, int] = (0, 0, 0)
) -> bytes:
    """Encode a plain RGB PNG of the given size (black by default)."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return buffer.getvalue()


COCO_TRIPLE = {
    "images": [
        {"id": 1, "file_name": "val_0.png", "width": 40, "height": 20},
        {"id": 2, "file_name": "val_1.png", "width": 40, "height": 20},
        {"id": 3, "file_name": "val_2.png", "width": 40, "height": 20},
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "bbox": [2.0, 2.0, 10.0, 8.0],
            "segmentation": [[2, 2, 12, 2, 12, 10, 2, 10]],
            "category_id_1": 1,
            "category_id_2": 6,
            "category_id_3": 1,
        },
        {
            "id": 2,
            "image_id": 1,
            "bbox": [30.0, 5.0, 20.0, 5.0],
            "segmentation": [[30, 5, 50, 5, 50, 10]],
            "category_id_1": 0,
            "category_id_2": 0,
            "category_id_3": 0,
        },
        {
            "id": 3,
            "image_id": 99,
            "bbox": [1.0, 1.0, 1.0, 1.0],
            "segmentation": [[1, 1, 2, 1, 2, 2]],
            "category_id_1": 0,
            "category_id_2": 0,
            "category_id_3": 2,
        },
    ],
    "categories_1": [{"id": i, "name": str(i + 1)} for i in range(4)],
    "categories_2": [{"id": i, "name": str(i + 1)} for i in range(8)],
    "categories_3": [
        {"id": 0, "name": "Impacted"},
        {"id": 1, "name": "Caries"},
        {"id": 2, "name": "Periapical Lesion"},
        {"id": 3, "name": "Deep Caries"},
    ],
}

LABELME_TEST_0 = {
    "version": "4.5.5",
    "flags": {},
    "shapes": [
        {
            "label": "1-çürük-27",
            "points": [[2, 2], [12, 2], [12, 10]],
            "shape_type": "polygon",
        },
        {
            "label": "6-gömülü-38",
            "points": [[30, 5], [45, 5], [30, 15]],
            "shape_type": "polygon",
        },
        {
            "label": "bad-label",
            "points": [[1, 1], [3, 1], [3, 3]],
            "shape_type": "polygon",
        },
        {
            "label": "2-küretaj-99",
            "points": [[1, 1], [3, 1], [3, 3]],
            "shape_type": "polygon",
        },
    ],
    "imagePath": "test_0.png",
    "imageData": None,
    "imageWidth": 40,
    "imageHeight": 20,
}


@pytest.fixture()
def dentex_root(tmp_path: Path) -> Path:
    """Write the three expected DENTEX inputs with planted defects."""
    root = tmp_path / "dentex"
    root.mkdir()
    xrays = "validation_data/quadrant_enumeration_disease/xrays"
    with zipfile.ZipFile(root / "validation_data.zip", "w") as archive:
        archive.writestr(f"{xrays}/val_0.png", png_bytes(40, 20))
        archive.writestr(f"{xrays}/val_1.png", png_bytes(41, 20))
        archive.writestr(f"{xrays}/val_extra.png", png_bytes(10, 10))
        archive.writestr(
            f"{xrays}/.ipynb_checkpoints/val_0-checkpoint.png", png_bytes(40, 20)
        )
    (root / "validation_triple.json").write_text(
        json.dumps(COCO_TRIPLE), encoding="utf-8"
    )
    with zipfile.ZipFile(root / "test_data.zip", "w") as archive:
        archive.writestr("disease/input/test_0.png", png_bytes(40, 20))
        archive.writestr("disease/input/test_1.png", png_bytes(40, 20))
        archive.writestr("disease/label/test_0.json", json.dumps(LABELME_TEST_0))
    return root


TRAIN_SUBSET = "training_data/quadrant-enumeration-disease"
TRAIN_TRIPLE = {
    "images": [
        {"id": 1, "file_name": "train_0.png", "width": 40, "height": 20},
        {"id": 2, "file_name": "train_1.png", "width": 40, "height": 20},
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "bbox": [2.0, 2.0, 10.0, 8.0],
            "segmentation": [[2, 2, 12, 2, 12, 10, 2, 10]],
            "category_id_1": 0,
            "category_id_2": 7,
            "category_id_3": 3,
        },
        {
            "id": 2,
            "image_id": 2,
            "bbox": [5.0, 5.0, 4.0, 4.0],
            "segmentation": [[5, 5, 9, 5, 9, 9]],
            "category_id_1": 1,
            "category_id_2": 0,
            "category_id_3": 0,
        },
    ],
    "categories_1": COCO_TRIPLE["categories_1"],
    "categories_2": COCO_TRIPLE["categories_2"],
    "categories_3": COCO_TRIPLE["categories_3"],
}


@pytest.fixture()
def dentex_root_with_training(dentex_root: Path) -> Path:
    """Add training_data.zip (and its extracted JSON) to the synthetic root."""
    text = json.dumps(TRAIN_TRIPLE)
    with zipfile.ZipFile(dentex_root / "training_data.zip", "w") as archive:
        archive.writestr("training_data/quadrant/xrays/train_0.png", png_bytes(30, 10))
        archive.writestr(
            f"{TRAIN_SUBSET}/xrays/train_0.png", png_bytes(40, 20, (9, 9, 9))
        )
        archive.writestr(f"{TRAIN_SUBSET}/xrays/train_1.png", png_bytes(40, 20))
        archive.writestr(
            f"{TRAIN_SUBSET}/train_quadrant_enumeration_disease.json", text
        )
    (dentex_root / "train_quadrant_enumeration_disease.json").write_text(text, "utf-8")
    return dentex_root


@pytest.fixture()
def split_root(tmp_path: Path):
    """Synthetic training set for the split, materialisation and bundle tests."""
    from synthetic import build_split_root

    return build_split_root(tmp_path)


@pytest.fixture()
def prepared(split_root):
    """Split outputs plus a one-image benchmark, as the real pipeline leaves them."""
    import csv as csv_module

    import yaml

    from src.data.split_dataset import split_dataset, write_outputs

    root, config, _ = split_root
    write_outputs(split_dataset(config, root), root / config["split"]["output_dir"])
    bench = root / "data/processed/yolo_validation"
    (bench / "labels").mkdir(parents=True)
    (bench / "labels/val_0.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with (bench / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv_module.writer(handle, lineterminator="\n")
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
        writer.writerow([1, 1, "val_0.png", "labels/val_0.txt", 1, 1, "Caries", 27])
    config["benchmark"] = {
        "archive": "data/raw/dentex/validation_data.zip",
        "images_prefix": "validation_data/xrays/",
        "yolo_dir": "data/processed/yolo_validation",
    }
    yolo = {
        "dataset_dir": "data/processed/yolo_dataset",
        "smoke": {
            "images": {"train": 3, "dev": 2},
            "dataset_dir": "data/processed/yolo_smoke",
        },
    }
    (root / "configs").mkdir()
    (root / "configs/dataset.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (root / "configs/yolo_baseline.yaml").write_text(
        yaml.safe_dump(yolo), encoding="utf-8"
    )
    return root, config


@pytest.fixture()
def dentex_like_csv(tmp_path):
    """Fake rows with the DENTEX columns: 40 radiographs, 5 teeth each."""
    import numpy as np
    import pandas as pd

    from src.models.tabular_baseline import DENTEX_OPTIONS

    rng = np.random.default_rng(0)
    n = 200
    numeric = set(DENTEX_OPTIONS["features"]) - set(DENTEX_OPTIONS["categorical"])
    df = pd.DataFrame({name: rng.normal(size=n) for name in sorted(numeric)})
    df["annotation_id"] = range(n)
    df["file_name"] = np.repeat([f"img_{i}.png" for i in range(40)], 5)
    df["partition"] = np.where(np.arange(n) < 150, "train", "dev")
    df["quadrant"] = 1
    df["tooth_number"] = np.tile([1, 2, 3, 4, 5], 40)
    df["fdi_tooth"] = 10 + df["tooth_number"]
    df["diagnosis"] = np.tile(["Caries", "Impacted", "Deep Caries", "Caries"], 50)
    df.loc[1, "fdi_tooth"] = df.loc[0, "fdi_tooth"]  # one tooth, two diagnoses
    path = tmp_path / "dentex_like.csv"
    df.to_csv(path, index=False)
    return path
