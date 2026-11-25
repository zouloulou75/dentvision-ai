"""Inventory tests on synthetic fixtures (see conftest.py for the planted defects)."""

import csv

from PIL import Image

from src.data.build_inventory import (
    INVENTORY_FIELDS,
    annotation_statistics,
    collect,
    main,
    plot_class_distribution,
)


def by_name(rows):
    return {row["file_name"]: row for row in rows}


def test_every_image_is_listed_once_with_real_and_declared_sizes(dentex_root):
    images, _ = collect(dentex_root)
    validation = by_name(r for r in images if r["split"] == "validation")
    test = by_name(r for r in images if r["split"] == "test")
    assert sorted(validation) == [
        "val_0.png",
        "val_1.png",
        "val_2.png",
        "val_extra.png",
    ]
    assert sorted(test) == ["test_0.png", "test_1.png"]
    assert validation["val_0.png"]["annotation_count"] == 2
    assert validation["val_0.png"]["labels"] == "Caries:1;Impacted:1"
    assert validation["val_0.png"]["source_image_id"] == 1
    assert (
        validation["val_1.png"]["png_width"],
        validation["val_1.png"]["annotated_width"],
    ) == (41, 40)
    assert validation["val_2.png"]["in_archive"] is False
    assert validation["val_extra.png"]["in_annotations"] is False
    assert test["test_1.png"]["annotation_count"] == 0
    assert test["test_0.png"]["annotation_tool_version"] == "4.5.5"


def test_labels_are_kept_verbatim_and_no_metadata_is_invented(dentex_root):
    images, _ = collect(dentex_root)
    test_0 = by_name(images)["test_0.png"]
    assert test_0["labels"] == "1-çürük:1;2-küretaj-99:1;6-gömülü:1;bad-label:1"
    assert test_0["taxonomy"] == "turkish-8-labels"
    assert set(images[0]) == set(INVENTORY_FIELDS)
    invented = {"patient_id", "age", "sex", "device", "acquisition_date"}
    assert invented.isdisjoint(INVENTORY_FIELDS)


def test_statistics_geometry(dentex_root):
    _, shapes = collect(dentex_root)
    stats = {(r["split"], r["label"]): r for r in annotation_statistics(shapes)}
    caries = stats[("validation", "Caries")]
    assert caries["annotations"] == 1 and caries["share_of_split"] == 0.5
    assert (caries["median_box_width_px"], caries["median_box_height_px"]) == (
        10.0,
        8.0,
    )
    assert caries["median_box_area_fraction"] == 0.1
    assert caries["median_polygon_vertices"] == 4.0
    assert caries["distinct_teeth"] == 1
    assert len([key for key in stats if key[0] == "test"]) == 4


def test_chart_handles_extreme_ratios(tmp_path):
    stats = [
        {"split": "validation", "label": "Caries", "annotations": 1000},
        {"split": "validation", "label": "Deep Caries", "annotations": 1},
        {"split": "test", "label": "8-kırık", "annotations": 3},
    ]
    output = tmp_path / "chart.png"
    plot_class_distribution(stats, output)
    with Image.open(output) as chart:
        assert chart.mode == "RGB" and chart.width == 900


def test_cli_writes_three_outputs(dentex_root, tmp_path):
    assert main(["--root", str(dentex_root), "--output-dir", str(tmp_path)]) == 0
    for name in (
        "dataset_inventory.csv",
        "annotation_statistics.csv",
        "class_distribution.png",
    ):
        assert (tmp_path / name).stat().st_size > 0
    with (tmp_path / "dataset_inventory.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6 and tuple(rows[0]) == INVENTORY_FIELDS


def test_cli_reports_missing_inputs(tmp_path, capsys):
    assert main(["--root", str(tmp_path), "--output-dir", str(tmp_path / "out")]) == 1
    assert "Missing DENTEX inputs" in capsys.readouterr().out


def test_training_split_is_inventoried_from_its_own_folder(dentex_root_with_training):
    images, shapes = collect(dentex_root_with_training)
    training = by_name(r for r in images if r["split"] == "training")
    assert sorted(training) == ["train_0.png", "train_1.png"]
    assert training["train_0.png"]["png_width"] == 40  # not quadrant/train_0 (30 px)
    assert training["train_0.png"]["labels"] == "Deep Caries:1"
    assert training["train_0.png"]["taxonomy"] == "dentex-4-diagnoses"
    assert sum(r["split"] == "training" for r in shapes) == 2
