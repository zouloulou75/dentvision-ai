"""Convert DENTEX COCO-triple diagnosis annotations to YOLO detection labels.

Train only on the official training split. Running this on the validation
split verifies the pipeline; validation and test images are for evaluation only.

Output directory (a non-empty one is never overwritten)::

    labels/<image stem>.txt   one line per annotation: "<class> <xc> <yc> <w> <h>"
    images/<file name>        only with --copy-images, bytes copied from the zip
    class_mapping.json        YOLO class id -> verified diagnosis name
    manifest.csv              one row per label line: source ids -> file and line
    conversion_report.json    counts, rejected annotations, excluded images

Rules:
- Classes are the four verified diagnosis categories (``categories_3``); the
  YOLO id equals the source category id.
- Every annotation gives its own line: several diagnoses on one tooth stay
  separate lines, never merged.
- Images without an accepted annotation are excluded and listed: an absent
  label is not evidence of a healthy tooth or image.
- Malformed boxes, unknown category or image ids, unsafe file names and
  JSON/PNG size disagreements are rejected and reported, never repaired.
- Images are matched by file name under ``--images-prefix``; a name found in
  several folders stops the conversion (DENTEX's training subsets reuse names).
- ``--exclude-identical-to`` drops images byte-identical to an evaluation image.
- Output is byte-identical across runs (sorted ids, fixed precision, no clock).

Examples::

    python -m src.data.convert_to_yolo --output data/processed/yolo_validation
    python -m src.data.convert_to_yolo \
        --annotations data/raw/dentex/train_quadrant_enumeration_disease.json \
        --images-zip data/raw/dentex/training_data.zip \
        --images-prefix training_data/quadrant-enumeration-disease/xrays/ \
        --exclude-identical-to data/raw/dentex/validation_data.zip \
        --exclude-identical-to data/raw/dentex/test_data.zip \
        --output data/processed/yolo_train
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from src.data.audit_dentex import (
    DEFAULT_ROOT,
    VALIDATION_JSON,
    VALIDATION_ZIP,
    category_levels,
    fdi_tooth,
    png_fingerprints,
    zip_png_sizes,
)

VERIFIED_DIAGNOSES: dict[int, str] = {
    0: "Impacted",
    1: "Caries",
    2: "Periapical Lesion",
    3: "Deep Caries",
}
DEFAULT_OUTPUT = Path("data/processed/yolo_validation")
PURPOSE = (
    "Train only on the training split: validation and test images must not be "
    "used for training."
)
MANIFEST_FIELDS = (
    "annotation_id",
    "image_id",
    "file_name",
    "label_file",
    "line",
    "class_id",
    "class_name",
    "fdi_tooth",
)


def check_diagnosis_categories(doc: dict[str, Any]) -> None:
    """Raise ValueError unless ``categories_3`` is exactly the verified four."""
    found = {c.get("id"): c.get("name") for c in doc.get("categories_3", [])}
    if found != VERIFIED_DIAGNOSES:
        raise ValueError(
            f"categories_3 {found} differ from the verified {VERIFIED_DIAGNOSES}"
        )


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def yolo_box(bbox: Any, width: int, height: int) -> tuple[float, float, float, float]:
    """Convert a COCO ``[x, y, w, h]`` pixel box to normalised YOLO ``(xc, yc, w, h)``.

    Raises ValueError for anything malformed: wrong length, non-finite or
    non-numeric values, non-positive sizes, or a box extending past the image.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox must be 4 numbers, got {bbox!r}")
    if not all(_is_number(v) for v in bbox):
        raise ValueError(f"bbox values must be finite numbers, got {bbox!r}")
    if not (_is_number(width) and _is_number(height) and width > 0 and height > 0):
        raise ValueError(f"invalid image size {width!r}x{height!r}")
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"bbox width and height must be positive, got {bbox!r}")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(f"bbox {bbox!r} extends outside the {width}x{height} image")
    return (x + w / 2) / width, (y + h / 2) / height, w / width, h / height


def _check_image(image: dict[str, Any], sizes: dict[str, tuple[int, int]]) -> None:
    name = image.get("file_name")
    # File names become output paths: only plain names, no directories.
    if not isinstance(name, str) or name in {"", ".", ".."}:
        raise ValueError(f"unsafe or invalid file name {name!r}")
    if PurePosixPath(name).name != name or "\\" in name:
        raise ValueError(f"unsafe or invalid file name {name!r}")
    actual = sizes.get(name)
    if actual is None:
        raise ValueError(f"{name} not found in the image archive")
    declared = (image.get("width"), image.get("height"))
    if actual != declared:
        raise ValueError(f"{name} is {actual[0]}x{actual[1]} but JSON says {declared}")


def _id_order(ann: dict[str, Any]) -> tuple[int, int, str]:
    """Sort key: integer ids numerically, any other id (even missing) after them."""
    ann_id = ann.get("id")
    return (0, ann_id, "") if type(ann_id) is int else (1, 0, repr(ann_id))


def convert(
    doc: dict[str, Any],
    image_sizes: dict[str, tuple[int, int]],
    exclude: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert a COCO-triple document to YOLO lines without touching the disk.

    ``image_sizes`` maps file names to the real PNG ``(width, height)``;
    ``exclude`` maps file names to leave out to the reason they are left out.
    Returns ``{"labels": {name: [line, ...]}, "manifest": [...], "report": {...}}``.
    """
    exclude = exclude or {}
    skipped = 0
    check_diagnosis_categories(doc)
    levels = category_levels(doc)
    images = {img.get("id"): img for img in doc["images"]}
    labels: dict[str, list[str]] = {}
    manifest: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    teeth: dict[tuple[str, int], list[str]] = {}
    for ann in sorted(doc["annotations"], key=_id_order):
        image = images.get(ann.get("image_id"))
        try:
            if ann.get("id") in seen_ids:
                raise ValueError(f"duplicate annotation id {ann.get('id')!r}")
            seen_ids.add(ann.get("id"))
            if image is None:
                raise ValueError(f"unknown image_id {ann.get('image_id')!r}")
            _check_image(image, image_sizes)
            class_id = ann.get("category_id_3")
            if type(class_id) is not int or class_id not in VERIFIED_DIAGNOSES:
                raise ValueError(f"unknown diagnosis category {class_id!r}")
            tooth = fdi_tooth(levels, ann)
            if tooth is None:
                raise ValueError("unknown quadrant/enumeration category")
            box = yolo_box(ann.get("bbox"), image["width"], image["height"])
        except ValueError as error:
            rejected.append(
                {
                    "annotation_id": ann.get("id"),
                    "image_id": ann.get("image_id"),
                    "reason": str(error),
                }
            )
            continue
        name = image["file_name"]
        if name in exclude:
            skipped += 1
            continue
        lines = labels.setdefault(name, [])
        lines.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in box))
        teeth.setdefault((name, tooth), []).append(VERIFIED_DIAGNOSES[class_id])
        manifest.append(
            {
                "annotation_id": ann["id"],
                "image_id": image["id"],
                "file_name": name,
                "label_file": f"labels/{PurePosixPath(name).stem}.txt",
                "line": len(lines),
                "class_id": class_id,
                "class_name": VERIFIED_DIAGNOSES[class_id],
                "fdi_tooth": tooth,
            }
        )
    manifest.sort(key=lambda row: (row["file_name"], row["line"]))
    excluded = {
        str(img.get("file_name")): exclude.get(
            img.get("file_name"), "no accepted annotation (not assumed healthy)"
        )
        for img in images.values()
        if img.get("file_name") not in labels
    }
    report = {
        "purpose": PURPOSE,
        "classes": list(VERIFIED_DIAGNOSES.values()),
        "images_in_annotations": len(images),
        "images_converted": len(labels),
        "images_excluded": dict(sorted(excluded.items())),
        "annotations_in_file": len(doc["annotations"]),
        "annotations_converted": len(manifest),
        "annotations_rejected": rejected,
        "annotations_skipped_in_excluded_images": skipped,
        "class_counts": {
            name: sum(row["class_id"] == cid for row in manifest)
            for cid, name in VERIFIED_DIAGNOSES.items()
        },
        "teeth_with_multiple_diagnoses": [
            {"file_name": name, "fdi_tooth": tooth, "diagnoses": diagnoses}
            for (name, tooth), diagnoses in sorted(teeth.items())
            if len(diagnoses) > 1
        ],
    }
    return {"labels": labels, "manifest": manifest, "report": report}


def _identical_to(
    archive: zipfile.ZipFile, members: dict[str, str], references: list[Path]
) -> dict[str, str]:
    """Map selected file names to a reason when their bytes match a reference PNG."""
    prints: dict[tuple[int, int], str] = {}
    for path in references:
        with zipfile.ZipFile(path) as other:
            for key, name in png_fingerprints(other).items():
                prints[key] = f"{path.name}:{name}"
    exclude = {}
    for name, member in members.items():
        info = archive.getinfo(member)
        match = prints.get((info.CRC, info.file_size))
        if match:
            exclude[name] = f"identical to evaluation image {match}"
    return exclude


def write_yolo_dataset(
    annotations: Path,
    images_zip: Path,
    output: Path,
    copy_images: bool = False,
    images_prefix: str = "",
    exclude_identical_to: list[Path] | None = None,
) -> dict[str, Any]:
    """Convert ``annotations`` using images under ``images_prefix`` in ``images_zip``.

    Refuses a non-empty ``output`` so stale labels can never mix with new ones,
    and refuses image names that occur in several folders of the archive.
    Images byte-identical to a PNG in ``exclude_identical_to`` are left out.
    Returns the conversion report.
    """
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; remove it to re-run")
    doc = json.loads(annotations.read_text(encoding="utf-8"))
    references = exclude_identical_to or []
    with zipfile.ZipFile(images_zip) as archive:
        png_sizes = zip_png_sizes(archive, images_prefix)
        names = Counter(PurePosixPath(n).name for n in png_sizes)
        clashes = sorted(n for n, count in names.items() if count > 1)
        if clashes:
            raise ValueError(
                f"{len(clashes)} image names occur in several folders of "
                f"{images_zip} (e.g. {clashes[:3]}); select one with --images-prefix"
            )
        members = {PurePosixPath(n).name: n for n in png_sizes}
        sizes = {PurePosixPath(n).name: s for n, s in png_sizes.items()}
        result = convert(doc, sizes, _identical_to(archive, members, references))
        (output / "labels").mkdir(parents=True)
        for name, lines in sorted(result["labels"].items()):
            label_file = output / "labels" / f"{PurePosixPath(name).stem}.txt"
            label_file.write_text(
                "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
            )
        if copy_images:
            (output / "images").mkdir()
            for name in sorted(result["labels"]):
                (output / "images" / name).write_bytes(archive.read(members[name]))
    mapping = {
        "purpose": PURPOSE,
        "source": "categories_3 of the DENTEX COCO-triple annotation file",
        "classes": [
            {"yolo_id": cid, "name": name, "source_category_id": cid}
            for cid, name in VERIFIED_DIAGNOSES.items()
        ],
    }
    report = {
        "source_annotations": annotations.as_posix(),
        "source_images": images_zip.as_posix(),
        "images_prefix": images_prefix,
        "excluded_if_identical_to": [path.as_posix() for path in references],
        **result["report"],
    }
    for file_name, payload in (
        ("class_mapping.json", mapping),
        ("conversion_report.json", report),
    ):
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        (output / file_name).write_text(text, encoding="utf-8", newline="\n")
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["manifest"])
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 1 when any annotation was rejected."""
    parser = argparse.ArgumentParser(description="Convert COCO-triple to YOLO labels.")
    parser.add_argument(
        "--annotations", type=Path, default=DEFAULT_ROOT / VALIDATION_JSON
    )
    parser.add_argument(
        "--images-zip", type=Path, default=DEFAULT_ROOT / VALIDATION_ZIP
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument(
        "--images-prefix", default="", help="folder of the images inside the zip"
    )
    parser.add_argument(
        "--exclude-identical-to",
        type=Path,
        action="append",
        default=[],
        help="zip of evaluation images; identical training images are dropped",
    )
    args = parser.parse_args(argv)
    report = write_yolo_dataset(
        args.annotations,
        args.images_zip,
        args.output,
        args.copy_images,
        args.images_prefix,
        args.exclude_identical_to,
    )
    print(PURPOSE)
    print(
        f"{report['annotations_converted']}/{report['annotations_in_file']} "
        f"annotations -> {report['images_converted']} label files in {args.output}; "
        f"{len(report['images_excluded'])} images excluded, "
        f"{len(report['annotations_rejected'])} annotations rejected"
    )
    for item in report["annotations_rejected"]:
        print(f"REJECTED annotation {item['annotation_id']}: {item['reason']}")
    return 1 if report["annotations_rejected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
