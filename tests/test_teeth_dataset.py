"""Tooth numbering dataset: partitions without leakage, FDI labels, Kaggle bundle."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.data.teeth_dataset import BUNDLE_CONFIGS, build, bundle, label_lines
from src.data.zip_images import dhash
from src.models.yolo_common import load_config

CLASSES = [f"{q}{n}" for q in range(1, 5) for n in range(1, 9)]
PREFIX = "teeth/xrays/"


def radiograph(seed, size=(200, 100)):
    pixels = np.random.default_rng(seed).integers(0, 255, (10, 20), dtype=np.uint8)
    return Image.fromarray(pixels).resize(size, Image.Resampling.BICUBIC)


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def teeth_root(tmp_path):
    names = ["dev.png", "official.png", "train.png", "train_copy.png"]
    seeds = [1, 2, 3, 3]
    document = {
        "images": [
            {"id": i, "file_name": n, "width": 200, "height": 100}
            for i, n in enumerate(names)
        ],
        "categories_1": [{"id": i, "name": i + 1} for i in range(4)],
        "categories_2": [{"id": i, "name": str(i + 1)} for i in range(8)],
        "annotations": [
            {
                "image_id": i,
                "bbox": [20, 10, 40, 20],
                "category_id_1": 3,
                "category_id_2": 7,
            }
            for i in range(4)
        ],
    }
    document["annotations"].append(
        {**document["annotations"][2], "bbox": [190, 10, 40, 20]}  # outside the image
    )
    with zipfile.ZipFile(tmp_path / "teeth.zip", "w") as archive:
        for name, seed in zip(names, seeds):
            archive.writestr(PREFIX + name, png(radiograph(seed)))
        archive.writestr("teeth/boxes.json", json.dumps(document))
    with zipfile.ZipFile(tmp_path / "official.zip", "w") as archive:
        archive.writestr("a.png", png(radiograph(2, size=(300, 150))))  # resized copy
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/dev_manifest.csv").write_text(
        f"file_name,dhash\nx.png,{dhash(radiograph(1), 16):064x}\n"
    )
    detection = {
        "near_duplicates": {"hash_size": 16, "max_hamming": 12},
        "leakage_references": {"validation": "official.zip"},
        "split": {"output_dir": "splits"},
        "storage": {"min_free_gb": 0},
    }
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump(detection))
    config = {
        "classes": CLASSES,
        "training": {
            "archive": "teeth.zip",
            "images_prefix": PREFIX,
            "annotations_member": "teeth/boxes.json",
        },
        "detection_config": "dataset.yaml",
        "images": {"max_side": 100, "jpeg_quality": 90},
        "split": {"output_dir": "out"},
    }
    return tmp_path, config, document


def test_evaluation_radiographs_never_reach_training(teeth_root):
    root, config, _ = teeth_root
    summary = build(config, root)
    assert [p.name for p in (root / "out/images/train").iterdir()] == ["train.jpg"]
    assert [p.name for p in (root / "out/images/dev").iterdir()] == ["dev.jpg"]
    assert summary["excluded_official"] == 1
    assert summary["excluded_duplicate_or_empty"] == 1
    with Image.open(root / "out/images/train/train.jpg") as image:
        assert image.size == (100, 50)
    with pytest.raises(FileExistsError):
        build(config, root)


def test_labels_use_fdi_numbers_and_skip_unusable_boxes(teeth_root):
    lines, skipped = label_lines(teeth_root[2], CLASSES)
    assert skipped == 1
    assert lines["train.png"] == ["31 0.200000 0.200000 0.200000 0.200000"]
    assert CLASSES[31] == "48"


def test_bundle_unpacks_at_the_repository_root(teeth_root):
    root, config, _ = teeth_root
    build(config, root)
    (root / "configs").mkdir()
    for name in BUNDLE_CONFIGS:
        (root / name).write_text("x")
    bundle(config, root / "build/teeth.zip", root)
    names = zipfile.ZipFile(root / "build/teeth.zip").namelist()
    assert {"out/images/train/train.jpg", "out/labels/train/train.txt"} <= set(names)
    assert set(BUNDLE_CONFIGS) <= set(names)


def test_real_configuration_is_valid_and_never_mirrors():
    config = load_config(
        Path("configs/yolo_baseline.yaml"),
        Path("configs/yolo_experiments.yaml"),
        "yolo11s-teeth-1024",
    )
    assert config["classes"] == CLASSES
    assert config["augment"]["fliplr"] == 0  # a mirror would turn tooth 18 into 28
    assert config["mlflow"]["registered_model_name"] == "dentvision-tooth-detector"
