"""Audit tests on synthetic fixtures (see conftest.py for the planted defects)."""

import io
import json
import zipfile

import pytest
from PIL import Image

from src.data.audit_dentex import (
    audit_coco_triple,
    audit_dentex,
    audit_labelme_zip,
    detect_format,
    main,
    parse_labelme_label,
    png_size,
    render_markdown,
)


def test_png_size_reads_header_and_rejects_other_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (7, 3)).save(buffer, format="PNG")
    assert png_size(buffer.getvalue()[:24]) == (7, 3)
    with pytest.raises(ValueError):
        png_size(b"GIF89a" + b"\0" * 20)


def test_detect_format():
    triple = {"images": [], "annotations": []}
    triple.update({f"categories_{n}": [] for n in (1, 2, 3)})
    assert detect_format(triple) == "coco-triple"
    assert detect_format({"images": [], "annotations": []}) == "coco"
    assert detect_format({"shapes": []}) == "labelme"
    assert detect_format([1, 2]) == "unknown"


def test_parse_labelme_label():
    assert parse_labelme_label("1-çürük-27") == (1, "çürük", 27)
    for bad in ("bad-label", "2-küretaj-99", "1-çürük-27-x"):
        with pytest.raises(ValueError):
            parse_labelme_label(bad)


def test_missing_inputs_are_reported_not_invented(tmp_path):
    report = audit_dentex(tmp_path)
    assert report["missing_inputs"] == [
        "validation_data.zip",
        "validation_triple.json",
        "test_data.zip",
    ]
    assert "validation_annotations" not in report
    assert "test_annotations" not in report
    assert any("Missing inputs" in w for w in report["warnings"])


def test_validation_archive_summary(dentex_root):
    arc = audit_dentex(dentex_root)["validation_archive"]
    assert arc["file_count"] == 4
    assert arc["junk_entries"] == [
        "validation_data/quadrant_enumeration_disease/xrays/"
        ".ipynb_checkpoints/val_0-checkpoint.png"
    ]
    assert len(arc["duplicate_groups"]) == 1


def test_coco_triple_audit(dentex_root):
    val = audit_dentex(dentex_root)["validation_annotations"]
    assert val["format"] == "coco-triple"
    assert (val["image_count"], val["annotation_count"]) == (3, 3)
    assert val["class_counts"]["diagnosis"] == {
        "Impacted": 1,
        "Caries": 1,
        "Periapical Lesion": 1,
        "Deep Caries": 0,
    }
    assert val["annotations_per_image"] == {"min": 0, "median": 0, "max": 2}
    issues = val["issues"]
    assert issues["orphan_annotations"] == [3]
    assert issues["invalid_bboxes"] == [2]
    assert issues["segmentation_out_of_image"] == [2]
    assert issues["images_without_annotations"] == ["val_1.png", "val_2.png"]
    assert issues["images_missing_from_archive"] == ["val_2.png"]
    assert issues["archive_images_missing_from_json"] == ["val_extra.png"]
    assert issues["size_mismatches"] == ["val_1.png"]
    assert issues["unknown_category_ids"] == []


def test_labelme_audit(dentex_root):
    test = audit_dentex(dentex_root)["test_annotations"]
    assert test["format"] == "labelme"
    counts = (test["label_file_count"], test["image_count"], test["shape_count"])
    assert counts == (1, 2, 4)
    assert test["class_counts"] == {"1-çürük": 1, "6-gömülü": 1}
    assert test["class_glossary"]["6-gömülü"] == "impacted"
    issues = test["issues"]
    assert issues["malformed_labels"] == ["test_0: bad-label", "test_0: 2-küretaj-99"]
    assert issues["shapes_out_of_image"] == ["test_0"]
    assert issues["images_without_label"] == ["test_1"]
    assert issues["labels_without_image"] == []
    assert issues["size_mismatches"] == []


def test_warnings_flag_taxonomy_and_row_count(dentex_root):
    warnings = " ".join(audit_dentex(dentex_root)["warnings"])
    assert "Class taxonomies differ" in warnings
    assert "< 2000" in warnings
    assert "junk entries" in warnings


def test_cli_writes_json_and_markdown(dentex_root, tmp_path):
    out_json, out_md = tmp_path / "a.json", tmp_path / "a.md"
    args = [
        "--root",
        str(dentex_root),
        "--json",
        str(out_json),
        "--markdown",
        str(out_md),
    ]
    assert main(args) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["missing_inputs"] == []
    markdown = out_md.read_text(encoding="utf-8")
    headings = (
        "## Inputs",
        "## Validation annotations",
        "## Test annotations",
        "## Warnings",
    )
    for heading in headings:
        assert heading in markdown


def test_cli_fails_when_inputs_missing(tmp_path):
    args = ["--root", str(tmp_path), "--json", str(tmp_path / "a.json")]
    assert main(args + ["--markdown", str(tmp_path / "a.md")]) == 1


def test_markdown_handles_unknown_validation_format(tmp_path):
    (tmp_path / "validation_triple.json").write_text('{"foo": 1}', encoding="utf-8")
    report = audit_dentex(tmp_path)
    assert report["validation_annotations"] == {
        "format": "unknown",
        "top_level_keys": ["foo"],
    }
    assert "Top-level keys" in render_markdown(report)


def test_annotations_sharing_a_tooth_are_counted(dentex_root, tmp_path):
    doc = json.loads((dentex_root / "validation_triple.json").read_text("utf-8"))
    assert audit_coco_triple(doc, None)["issues"]["annotations_sharing_a_tooth"] == 0
    doc["annotations"].append({**doc["annotations"][0], "id": 4, "category_id_3": 3})
    assert audit_coco_triple(doc, None)["issues"]["annotations_sharing_a_tooth"] == 2

    shapes = [
        {"label": label, "points": [[1, 1], [3, 1], [3, 3]], "shape_type": "polygon"}
        for label in ("1-çürük-35", "2-küretaj-35", "1-çürük-36")
    ]
    label = {"shapes": shapes, "imageWidth": 10, "imageHeight": 10}
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as archive:
        archive.writestr("disease/label/test_9.json", json.dumps(label))
    with zipfile.ZipFile(tmp_path / "t.zip") as archive:
        issues = audit_labelme_zip(archive)["issues"]
    assert issues["annotations_sharing_a_tooth"] == 2


def test_training_split_is_audited_with_leakage_check(dentex_root_with_training):
    report = audit_dentex(dentex_root_with_training)
    train = report["training_annotations"]
    assert (train["image_count"], train["annotation_count"]) == (2, 2)
    assert train["class_counts"]["diagnosis"]["Deep Caries"] == 1
    assert train["issues"]["size_mismatches"] == []  # sizes read from the right folder
    identical = report["identical_to_evaluation"]
    disease = identical["training_data/quadrant-enumeration-disease"]
    assert disease["validation"] == ["train_1.png = val_0.png"]
    assert len(disease["test"]) == 1
    assert identical["training_data/quadrant"] == {"validation": [], "test": []}
    warnings = " ".join(report["warnings"])
    assert "Train only on training_data/quadrant-enumeration-disease/" in warnings
    assert "1 identical to validation" in warnings
    markdown = render_markdown(report)
    assert "## Training annotations" in markdown
    assert "## Training images identical to evaluation images" in markdown


def test_training_archive_is_optional(dentex_root):
    report = audit_dentex(dentex_root)
    assert report["missing_inputs"] == []
    assert "training_annotations" not in report
    assert "no (optional)" in render_markdown(report)
