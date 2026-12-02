"""COCO-triple -> YOLO conversion tests on synthetic fixtures (see conftest.py)."""

import copy
import json
import zipfile

import pytest

from src.data.convert_to_yolo import (
    check_diagnosis_categories,
    convert,
    main,
    write_yolo_dataset,
    yolo_box,
)

# Real sizes of the PNGs stored in the fixture archive.
SIZES = {"val_0.png": (40, 20), "val_1.png": (41, 20), "val_extra.png": (10, 10)}


def load_doc(dentex_root):
    return json.loads((dentex_root / "validation_triple.json").read_text("utf-8"))


def annotation(ann_id, image_id=1, class_id=1, bbox=(3.0, 3.0, 8.0, 6.0), q=1, t=6):
    return {
        "id": ann_id,
        "image_id": image_id,
        "bbox": list(bbox),
        "segmentation": [[3, 3, 11, 3, 11, 9]],
        "category_id_1": q,
        "category_id_2": t,
        "category_id_3": class_id,
    }


def test_yolo_box_normalises_centre_and_size():
    assert yolo_box([2.0, 2.0, 10.0, 8.0], 40, 20) == pytest.approx(
        (0.175, 0.3, 0.25, 0.4)
    )
    assert yolo_box([0, 0, 40, 20], 40, 20) == pytest.approx((0.5, 0.5, 1.0, 1.0))


@pytest.mark.parametrize(
    "bbox",
    [
        [1, 2, 3],
        "1,2,3,4",
        None,
        [1, 2, 3, float("nan")],
        [1, 2, float("inf"), 3],
        [True, 0, 1, 1],
        ["1", 0, 1, 1],
        [0, 0, 0, 5],
        [0, 0, 5, -1],
        [-1, 0, 5, 5],
        [36, 0, 5, 5],
        [0, 16, 5, 5],
    ],
)
def test_yolo_box_rejects_malformed_coordinates(bbox):
    with pytest.raises(ValueError):
        yolo_box(bbox, 40, 20)


@pytest.mark.parametrize("size", [(0, 20), (40, -1), (40.0, float("nan"))])
def test_yolo_box_rejects_invalid_image_size(size):
    with pytest.raises(ValueError):
        yolo_box([0, 0, 1, 1], *size)


def test_changed_taxonomy_is_refused(dentex_root):
    doc = load_doc(dentex_root)
    doc["categories_3"][0]["name"] = "Healthy"
    with pytest.raises(ValueError, match="verified"):
        check_diagnosis_categories(doc)
    with pytest.raises(ValueError):
        convert(doc, SIZES)


def test_convert_fixture_accepts_valid_and_reports_rest(dentex_root):
    result = convert(load_doc(dentex_root), SIZES)
    assert result["labels"] == {"val_0.png": ["1 0.175000 0.300000 0.250000 0.400000"]}
    report = result["report"]
    reasons = {r["annotation_id"]: r["reason"] for r in report["annotations_rejected"]}
    assert set(reasons) == {2, 3}
    assert "outside" in reasons[2] and "unknown image_id" in reasons[3]
    assert set(report["images_excluded"]) == {"val_1.png", "val_2.png"}
    assert "not assumed healthy" in report["images_excluded"]["val_1.png"]
    assert report["class_counts"]["Caries"] == 1
    assert result["manifest"] == [
        {
            "annotation_id": 1,
            "image_id": 1,
            "file_name": "val_0.png",
            "label_file": "labels/val_0.txt",
            "line": 1,
            "class_id": 1,
            "class_name": "Caries",
            "fdi_tooth": 27,
        }
    ]


def test_multiple_diagnoses_on_one_tooth_are_kept_separately(dentex_root):
    doc = load_doc(dentex_root)
    doc["annotations"].append(annotation(4, class_id=2))  # same tooth 27 as id 1
    result = convert(doc, SIZES)
    lines = result["labels"]["val_0.png"]
    assert [line.split()[0] for line in lines] == ["1", "2"]
    assert result["report"]["teeth_with_multiple_diagnoses"] == [
        {
            "file_name": "val_0.png",
            "fdi_tooth": 27,
            "diagnoses": ["Caries", "Periapical Lesion"],
        }
    ]
    assert [row["line"] for row in result["manifest"]] == [1, 2]


@pytest.mark.parametrize("class_id", [7, -1, True, "1", None, 1.0])
def test_unknown_classes_are_rejected(dentex_root, class_id):
    doc = load_doc(dentex_root)
    doc["annotations"] = [annotation(10, class_id=class_id)]
    report = convert(doc, SIZES)["report"]
    assert report["annotations_converted"] == 0
    assert "unknown diagnosis category" in report["annotations_rejected"][0]["reason"]


def test_unknown_tooth_size_mismatch_duplicate_and_unsafe_names_rejected(dentex_root):
    doc = load_doc(dentex_root)
    doc["images"] += [
        {"id": 7, "file_name": "../evil.png", "width": 40, "height": 20},
        {"id": 8, "file_name": None, "width": 40, "height": 20},
    ]
    doc["annotations"] = [
        annotation(10, q=9),  # unknown quadrant
        annotation(11, image_id=2),  # val_1.png: PNG 41x20, JSON 40x20
        annotation(12, image_id=7),  # path traversal attempt
        annotation(13),
        annotation(13),  # duplicate id
        annotation(14, image_id=8),  # missing file name
        annotation(15, image_id=3),  # val_2.png: not in the archive
    ]
    report = convert(doc, {**SIZES, "../evil.png": (40, 20)})["report"]
    reasons = [r["reason"] for r in report["annotations_rejected"]]
    assert report["annotations_converted"] == 1
    assert any("quadrant/enumeration" in r for r in reasons)
    assert any("JSON says" in r for r in reasons)
    assert sum("unsafe" in r for r in reasons) == 2
    assert any("duplicate annotation id" in r for r in reasons)
    assert any("not found in the image archive" in r for r in reasons)


def test_annotations_without_ids_do_not_crash_ordering(dentex_root):
    doc = load_doc(dentex_root)
    doc["annotations"] = [annotation(None), annotation(None), annotation(5)]
    report = convert(doc, SIZES)["report"]
    assert report["annotations_converted"] == 2  # second missing id is a duplicate


def test_written_dataset_is_complete_and_deterministic(dentex_root, tmp_path):
    zip_path = dentex_root / "validation_data.zip"
    json_path = dentex_root / "validation_triple.json"
    first, second = tmp_path / "a", tmp_path / "b"
    write_yolo_dataset(json_path, zip_path, first)
    report = write_yolo_dataset(json_path, zip_path, second)
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert [p.as_posix() for p in files] == [
        "class_mapping.json",
        "conversion_report.json",
        "labels/val_0.txt",
        "manifest.csv",
    ]
    for rel in files:
        assert (first / rel).read_bytes() == (second / rel).read_bytes()
    assert (first / "labels/val_0.txt").read_text() == (
        "1 0.175000 0.300000 0.250000 0.400000\n"
    )
    mapping = json.loads((first / "class_mapping.json").read_text("utf-8"))
    assert [c["name"] for c in mapping["classes"]] == [
        "Impacted",
        "Caries",
        "Periapical Lesion",
        "Deep Caries",
    ]
    assert "must not be used for training" in report["purpose"]
    manifest = (first / "manifest.csv").read_text("utf-8").splitlines()
    assert manifest[0].startswith("annotation_id,image_id,file_name")
    assert manifest[1] == "1,1,val_0.png,labels/val_0.txt,1,1,Caries,27"


def test_non_empty_output_is_refused(dentex_root, tmp_path):
    (tmp_path / "stale.txt").write_text("old")
    with pytest.raises(FileExistsError):
        write_yolo_dataset(
            dentex_root / "validation_triple.json",
            dentex_root / "validation_data.zip",
            tmp_path,
        )


def test_copy_images_copies_original_bytes(dentex_root, tmp_path):
    zip_path = dentex_root / "validation_data.zip"
    write_yolo_dataset(
        dentex_root / "validation_triple.json", zip_path, tmp_path / "out", True
    )
    with zipfile.ZipFile(zip_path) as archive:
        original = archive.read(
            "validation_data/quadrant_enumeration_disease/xrays/val_0.png"
        )
    assert [p.name for p in (tmp_path / "out/images").iterdir()] == ["val_0.png"]
    assert (tmp_path / "out/images/val_0.png").read_bytes() == original


def test_cli_exit_code_reflects_rejections(dentex_root, tmp_path):
    zip_arg = ["--images-zip", str(dentex_root / "validation_data.zip")]
    fixture_json = str(dentex_root / "validation_triple.json")
    args = ["--annotations", fixture_json, "--output", str(tmp_path / "a")]
    assert main(args + zip_arg) == 1  # fixture contains bad annotations
    clean = copy.deepcopy(load_doc(dentex_root))
    clean["annotations"] = clean["annotations"][:1]
    clean_json = tmp_path / "clean.json"
    clean_json.write_text(json.dumps(clean), encoding="utf-8")
    args = ["--annotations", str(clean_json), "--output", str(tmp_path / "b")]
    assert main(args + zip_arg) == 0


def train_args(root, output):
    return [
        "--annotations",
        str(root / "train_quadrant_enumeration_disease.json"),
        "--images-zip",
        str(root / "training_data.zip"),
        "--output",
        str(output),
    ]


def test_ambiguous_image_names_are_refused(dentex_root_with_training, tmp_path):
    with pytest.raises(ValueError, match="--images-prefix"):
        main(train_args(dentex_root_with_training, tmp_path / "out"))


def test_training_conversion_excludes_evaluation_duplicates(
    dentex_root_with_training, tmp_path
):
    root, output = dentex_root_with_training, tmp_path / "out"
    args = train_args(root, output) + [
        "--images-prefix",
        "training_data/quadrant-enumeration-disease/xrays/",
        "--exclude-identical-to",
        str(root / "validation_data.zip"),
        "--copy-images",
    ]
    assert main(args) == 0
    report = json.loads((output / "conversion_report.json").read_text("utf-8"))
    assert report["images_converted"] == 1
    assert "identical to evaluation image" in report["images_excluded"]["train_1.png"]
    assert report["annotations_skipped_in_excluded_images"] == 1
    assert (output / "labels/train_0.txt").read_text().startswith("3 ")
    with zipfile.ZipFile(root / "training_data.zip") as archive:
        original = archive.read(
            "training_data/quadrant-enumeration-disease/xrays/train_0.png"
        )
    assert (output / "images/train_0.png").read_bytes() == original
