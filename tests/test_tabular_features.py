"""Tabular feasibility features on synthetic images (no model is trained)."""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from src.data.split_dataset import split_dataset, write_outputs
from src.data.tabular_features import (
    GLOBAL_FEATURES,
    analyse,
    build_rows,
    image_rows,
    intensity_features,
    main,
)


def test_intensity_features_on_known_arrays():
    flat = intensity_features(np.full((10, 10), 100, dtype=np.uint8))
    assert flat == {
        "mean_intensity": 100.0,
        "std_intensity": 0.0,
        "entropy": 0.0,
        "contrast": 0.0,
        "sharpness": 0.0,
    }
    halves = np.zeros((10, 10), dtype=np.uint8)
    halves[:, 5:] = 200
    stats = intensity_features(halves)
    assert stats["entropy"] == pytest.approx(1.0) and stats[
        "contrast"
    ] == pytest.approx(1.0)
    assert stats["sharpness"] > 0
    assert np.isnan(intensity_features(np.zeros((2, 2), dtype=np.uint8))["sharpness"])
    assert intensity_features(np.zeros((4, 4), dtype=np.uint8))["contrast"] == 0.0


def test_rows_repeat_global_statistics_and_crop_each_box():
    image = Image.fromarray(
        np.arange(60 * 40, dtype=np.uint32).reshape(40, 60).astype(np.uint8)
    )
    boxes = {
        "m": [
            {"annotation_id": 1, "bbox": [0, 0, 10, 10]},
            {"annotation_id": 2, "bbox": [30, 20, 20, 10]},
        ]
    }
    rows = image_rows(boxes, "m", image)
    assert [r["annotation_id"] for r in rows] == [1, 2]
    assert all(rows[0][f] == rows[1][f] for f in GLOBAL_FEATURES)
    assert rows[0]["roi_mean_intensity"] != rows[1]["roi_mean_intensity"]
    assert rows[1]["box_cx_rel"] == pytest.approx(40 / 60)
    assert "bbox" not in rows[0]


def test_build_and_analyse_on_synthetic_training_set(split_root, monkeypatch):
    root, config, n_annotations = split_root
    write_outputs(split_dataset(config, root), root / config["split"]["output_dir"])
    manifest = root / config["training"]["yolo_dir"] / "manifest.csv"
    with manifest.open(encoding="utf-8") as handle:
        ids = [int(r["annotation_id"]) for r in csv.DictReader(handle)]
    annotations = [{"id": i, "bbox": [5, 5, 20, 10]} for i in ids]
    (root / config["training"]["annotations"]).write_text(
        json.dumps({"annotations": annotations}), encoding="utf-8"
    )
    frame = build_rows(config, root)
    assert len(frame) == n_annotations and frame["file_name"].nunique() == 30
    assert set(frame["partition"]) == {"train", "dev"}
    assert set(frame["quadrant"]) == {"1"} and set(frame["tooth_number"]) == {"1"}
    report = analyse(frame, min_rows=40)
    assert report["rows"] == n_annotations and report["radiographs"] == 30
    assert report["missing_values"] == {}
    assert (
        report["rows_reach_minimum"] and not report["independent_units_reach_minimum"]
    )
    # 20 synthetic images carry more than Caries, all on tooth 11
    assert report["teeth_with_several_diagnoses"] == 20
    assert report["share_of_variance_between_radiographs"]["img_mean_intensity"] > 0.99
    config_path = root / "dataset.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.chdir(root)
    assert main(["--config", str(config_path), "--workers", "1"]) == 0
    assert (root / "reports/tabular_feasibility.json").exists()
