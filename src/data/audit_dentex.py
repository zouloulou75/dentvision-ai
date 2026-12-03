"""Audit the local DENTEX archives without extracting them.

Inputs (default ``data/raw/dentex/``): ``validation_data.zip``,
``validation_triple.json`` and ``test_data.zip``. Outputs a JSON report and a
Markdown summary of archive structure, annotation formats, class counts and
integrity issues. Images are never decompressed beyond their PNG header.

Example::

    python -m src.data.audit_dentex --root data/raw/dentex
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import zipfile
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_ROOT = Path("data/raw/dentex")
VALIDATION_ZIP = "validation_data.zip"
VALIDATION_JSON = "validation_triple.json"
TEST_ZIP = "test_data.zip"
EXPECTED_FILES = (VALIDATION_ZIP, VALIDATION_JSON, TEST_ZIP)
# Optional training archive: of its four subsets, only one carries diagnoses.
TRAIN_ZIP = "training_data.zip"
TRAIN_SUBSET = "training_data/quadrant-enumeration-disease/"
TRAIN_JSON_MEMBER = TRAIN_SUBSET + "train_quadrant_enumeration_disease.json"
TRAIN_IMAGES_PREFIX = TRAIN_SUBSET + "xrays/"
JUNK_MARKERS = (".ipynb_checkpoints", "__MACOSX", ".DS_Store")
COCO_LEVELS = {"quadrant": 1, "enumeration": 2, "diagnosis": 3}
FDI_TEETH = frozenset(q * 10 + t for q in range(1, 5) for t in range(1, 9))
# Project guide, section 3.1: minimum number of rows for the tabular dataset.
GUIDE_MIN_ROWS = 2000
# Indicative glosses of the Turkish names in the test labels; to be confirmed.
TURKISH_GLOSSARY = {
    "saglam": "sound / healthy",
    "çürük": "caries",
    "küretaj": "curettage",
    "kanal": "root canal",
    "çekim": "extraction",
    "gömülü": "impacted",
    "lezyon": "lesion",
    "kırık": "fracture",
}
DISCLAIMER = (
    "Research audit of dataset files. Labels are annotations shipped with DENTEX, "
    "not diagnoses produced by this project; nothing here is medical advice."
)

Shape = dict[str, Any]  # {"label": str, "tooth": int | None, "points": [(x, y)]}


def png_size(header: bytes) -> tuple[int, int]:
    """Return ``(width, height)`` from the first 24 bytes of a PNG file."""
    if len(header) < 24 or not header.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Not a PNG header")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def is_junk(name: str) -> bool:
    """Return True for editor/OS artefacts such as Jupyter checkpoints."""
    return any(marker in name for marker in JUNK_MARKERS)


def detect_format(doc: Any) -> str:
    """Name the annotation format of a parsed JSON document."""
    if isinstance(doc, dict) and {"images", "annotations"} <= doc.keys():
        triple = all(f"categories_{n}" in doc for n in COCO_LEVELS.values())
        return "coco-triple" if triple else "coco"
    if isinstance(doc, dict) and "shapes" in doc:
        return "labelme"
    return "unknown"


def parse_labelme_label(label: str) -> tuple[int, str, int]:
    """Split a test label such as ``1-çürük-27`` into (code, name, FDI tooth)."""
    code, name, tooth = label.split("-")
    fdi = int(tooth)
    if fdi not in FDI_TEETH:
        raise ValueError(f"Not an FDI permanent tooth number: {tooth}")
    return int(code), name, fdi


def _is_png(name: str) -> bool:
    return name.lower().endswith(".png") and not is_junk(name)


def zip_png_sizes(
    archive: zipfile.ZipFile, prefix: str = ""
) -> dict[str, tuple[int, int]]:
    """Map each non-junk PNG entry under ``prefix`` to its size (header only)."""
    sizes = {}
    for info in archive.infolist():
        if info.filename.startswith(prefix) and _is_png(info.filename):
            with archive.open(info) as handle:
                sizes[info.filename] = png_size(handle.read(24))
    return sizes


def png_fingerprints(archive: zipfile.ZipFile) -> dict[tuple[int, int], str]:
    """Map (CRC32, size) of each non-junk PNG to its member name.

    Equal fingerprints mean byte-identical files with near certainty; re-encoded
    near-duplicates are not detected.
    """
    return {
        (info.CRC, info.file_size): info.filename
        for info in archive.infolist()
        if _is_png(info.filename)
    }


def identical_images(
    training: zipfile.ZipFile, references: dict[str, dict[tuple[int, int], str]]
) -> dict[str, dict[str, list[str]]]:
    """Per training subset folder, the images byte-identical to each reference.

    ``references`` maps a split name to its :func:`png_fingerprints`. Entries
    read ``"<training image> = <reference image>"``.
    """
    found: dict[str, dict[str, list[str]]] = {}
    for info in training.infolist():
        if not _is_png(info.filename):
            continue
        path = PurePosixPath(info.filename)
        entry = found.setdefault(str(path.parent.parent), {s: [] for s in references})
        for split, prints in references.items():
            match = prints.get((info.CRC, info.file_size))
            if match:
                entry[split].append(f"{path.name} = {PurePosixPath(match).name}")
    return {
        subset: {split: sorted(names) for split, names in matches.items()}
        for subset, matches in sorted(found.items())
    }


def summarize_zip(archive: zipfile.ZipFile) -> dict[str, Any]:
    """Describe an archive from its central directory (no decompression)."""
    files = [info for info in archive.infolist() if not info.is_dir()]
    by_content: dict[tuple[int, int], list[str]] = {}
    for info in files:
        by_content.setdefault((info.CRC, info.file_size), []).append(info.filename)
    paths = [PurePosixPath(info.filename) for info in files]
    return {
        "file_count": len(files),
        "uncompressed_mb": round(sum(info.file_size for info in files) / 1e6, 1),
        "files_per_directory": dict(
            sorted(Counter(str(p.parent) for p in paths).items())
        ),
        "extensions": dict(sorted(Counter(p.suffix.lower() for p in paths).items())),
        "junk_entries": [info.filename for info in files if is_junk(info.filename)],
        # Same CRC32 and size: identical content with near certainty.
        "duplicate_groups": [sorted(g) for g in by_content.values() if len(g) > 1],
    }


def _stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def _size_summary(sizes: Iterable[tuple[int, int]]) -> dict[str, Any]:
    counts = Counter(sizes)
    return {
        "distinct": len(counts),
        "most_common": [
            {"size": f"{w}x{h}", "count": n} for (w, h), n in counts.most_common(5)
        ],
    }


def _out_of_bounds(points: Iterable[Iterable[float]], width: int, height: int) -> bool:
    return any(not (0 <= x <= width and 0 <= y <= height) for x, y in points)


def _bbox_ok(bbox: list[float], width: int, height: int) -> bool:
    x, y, w, h = bbox
    return w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= width and y + h <= height


def category_levels(doc: dict[str, Any]) -> dict[str, dict[int, str]]:
    """Map each COCO-triple level (quadrant, enumeration, diagnosis) to {id: name}."""
    return {
        level: {c["id"]: c["name"] for c in doc[f"categories_{n}"]}
        for level, n in COCO_LEVELS.items()
    }


def fdi_tooth(levels: dict[str, dict[int, str]], ann: dict[str, Any]) -> int | None:
    """FDI tooth number from quadrant and enumeration names (2, 7 -> 27).

    Returns None when either category id is unknown or the result is not a
    permanent-tooth FDI number.
    """
    quadrant = levels["quadrant"].get(ann.get("category_id_1"))
    number = levels["enumeration"].get(ann.get("category_id_2"))
    if quadrant is None or number is None or not f"{quadrant}{number}".isdigit():
        return None
    tooth = int(f"{quadrant}{number}")
    return tooth if tooth in FDI_TEETH else None


def _polygons(annotation: dict[str, Any]) -> list[list[tuple[float, float]]]:
    return [list(zip(flat[::2], flat[1::2])) for flat in annotation["segmentation"]]


def coco_shapes(doc: dict[str, Any], file_name: str) -> list[Shape]:
    """Return one image's COCO-triple annotations as labelled polygons.

    The label is the diagnosis name (``unknown-<id>`` for an unknown category);
    the tooth is the FDI number from :func:`fdi_tooth`.
    """
    levels = category_levels(doc)
    ids = [img["id"] for img in doc["images"] if img["file_name"] == file_name]
    if not ids:
        raise KeyError(f"{file_name} is not listed in the annotation file")
    return [
        {
            "label": levels["diagnosis"].get(
                ann["category_id_3"], f"unknown-{ann['category_id_3']}"
            ),
            "tooth": fdi_tooth(levels, ann),
            "points": polygon,
        }
        for ann in doc["annotations"]
        if ann["image_id"] == ids[0]
        for polygon in _polygons(ann)
    ]


def labelme_shapes(doc: dict[str, Any]) -> list[Shape]:
    """Return a LabelMe document's shapes; malformed labels keep ``tooth=None``."""
    shapes = []
    for shape in doc["shapes"]:
        try:
            code, name, tooth = parse_labelme_label(shape["label"])
            label: str = f"{code}-{name}"
        except ValueError:
            label, tooth = shape["label"], None
        points = [(float(x), float(y)) for x, y in shape["points"]]
        shapes.append({"label": label, "tooth": tooth, "points": points})
    return shapes


def audit_coco_triple(
    doc: dict[str, Any], archive_sizes: dict[str, tuple[int, int]] | None
) -> dict[str, Any]:
    """Audit ``validation_triple.json``; cross-check it with archive image sizes."""
    levels = category_levels(doc)
    images, anns = doc["images"], doc["annotations"]
    by_id = {img["id"]: img for img in images}
    per_image = Counter(ann["image_id"] for ann in anns)
    known = [ann for ann in anns if ann["image_id"] in by_id]
    teeth = Counter(
        (ann["image_id"], ann["category_id_1"], ann["category_id_2"]) for ann in anns
    )
    issues: dict[str, Any] = {
        "duplicate_image_ids": len(images) - len(by_id),
        "duplicate_file_names": len(images) - len({img["file_name"] for img in images}),
        "duplicate_annotation_ids": len(anns) - len({ann["id"] for ann in anns}),
        "orphan_annotations": [
            ann["id"] for ann in anns if ann["image_id"] not in by_id
        ],
        "unknown_category_ids": [
            ann["id"]
            for ann in anns
            if any(
                ann[f"category_id_{n}"] not in levels[lv]
                for lv, n in COCO_LEVELS.items()
            )
        ],
        "invalid_bboxes": [
            ann["id"]
            for ann in known
            if not _bbox_ok(
                ann["bbox"],
                by_id[ann["image_id"]]["width"],
                by_id[ann["image_id"]]["height"],
            )
        ],
        "segmentation_out_of_image": [
            ann["id"]
            for ann in known
            if any(
                _out_of_bounds(
                    poly,
                    by_id[ann["image_id"]]["width"],
                    by_id[ann["image_id"]]["height"],
                )
                for poly in _polygons(ann)
            )
        ],
        "images_without_annotations": sorted(
            img["file_name"] for img in images if img["id"] not in per_image
        ),
        # Several labels on one tooth: duplicate boxes with different classes.
        "annotations_sharing_a_tooth": sum(n for n in teeth.values() if n > 1),
    }
    if archive_sizes is not None:
        names = {img["file_name"] for img in images}
        issues["images_missing_from_archive"] = sorted(names - archive_sizes.keys())
        issues["archive_images_missing_from_json"] = sorted(
            archive_sizes.keys() - names
        )
        issues["size_mismatches"] = sorted(
            img["file_name"]
            for img in images
            if img["file_name"] in archive_sizes
            and archive_sizes[img["file_name"]] != (img["width"], img["height"])
        )
    return {
        "format": "coco-triple",
        "image_count": len(images),
        "annotation_count": len(anns),
        "class_counts": {
            level: {
                name: sum(
                    ann[f"category_id_{COCO_LEVELS[level]}"] == cid for ann in anns
                )
                for cid, name in sorted(names.items())
            }
            for level, names in levels.items()
        },
        "annotations_per_image": _stats([per_image.get(i, 0) for i in by_id]),
        "image_sizes": _size_summary((img["width"], img["height"]) for img in images),
        "issues": issues,
    }


def audit_labelme_zip(archive: zipfile.ZipFile) -> dict[str, Any]:
    """Audit the per-image LabelMe JSON files stored next to the PNGs."""
    png_sizes = {PurePosixPath(n).stem: s for n, s in zip_png_sizes(archive).items()}
    label_files = {
        PurePosixPath(n).stem: n
        for n in archive.namelist()
        if n.lower().endswith(".json") and not is_junk(n)
    }
    classes: Counter[str] = Counter()
    shape_types: Counter[str] = Counter()
    teeth: Counter[tuple[str, int]] = Counter()
    per_image, malformed, out_of_image, mismatched, not_labelme = [], [], set(), [], []
    embedded = 0
    for stem, name in sorted(label_files.items()):
        doc = json.loads(archive.read(name))
        if detect_format(doc) != "labelme":
            not_labelme.append(name)
            continue
        size = (doc["imageWidth"], doc["imageHeight"])
        if stem in png_sizes and png_sizes[stem] != size:
            mismatched.append(stem)
        embedded += doc.get("imageData") is not None
        shape_types.update(s["shape_type"] for s in doc["shapes"])
        shapes = labelme_shapes(doc)
        per_image.append(len(shapes))
        for shape in shapes:
            if shape["tooth"] is None:
                malformed.append(f"{stem}: {shape['label']}")
            else:
                classes[shape["label"]] += 1
                teeth[(stem, shape["tooth"])] += 1
            if _out_of_bounds(shape["points"], *size):
                out_of_image.add(stem)
    return {
        "format": "labelme",
        "label_pattern": "<code>-<turkish name>-<FDI tooth>",
        "label_file_count": len(label_files),
        "image_count": len(png_sizes),
        "shape_count": sum(per_image),
        "shape_types": dict(shape_types),
        "class_counts": dict(classes.most_common()),
        "class_glossary": {
            key: TURKISH_GLOSSARY.get(key.split("-", 1)[1], "unknown")
            for key in classes
        },
        "shapes_per_image": _stats(per_image),
        "image_sizes": _size_summary(png_sizes.values()),
        "issues": {
            "non_labelme_files": not_labelme,
            "malformed_labels": malformed,
            "shapes_out_of_image": sorted(out_of_image),
            "size_mismatches": mismatched,
            "labels_without_image": sorted(label_files.keys() - png_sizes.keys()),
            "images_without_label": sorted(png_sizes.keys() - label_files.keys()),
            "embedded_image_data": embedded,
            "annotations_sharing_a_tooth": sum(n for n in teeth.values() if n > 1),
        },
    }


def _warnings(report: dict[str, Any]) -> list[str]:
    notes = [
        "Counts describe images and annotations, not patients: no patient "
        "identifier is present, so patient-level leakage cannot be checked.",
    ]
    train = report.get("training_annotations", {})
    if "class_counts" in train:
        notes.append(
            f"Train only on {TRAIN_SUBSET}; validation and test data must not be "
            "used for training."
        )
    else:
        notes.append(
            "No training split is among the audited inputs; validation and test "
            "data must not be used for training."
        )
    if report["missing_inputs"]:
        notes.append(f"Missing inputs: {', '.join(report['missing_inputs'])}.")
    val = report.get("validation_annotations", {})
    test = report.get("test_annotations", {})
    if "class_counts" in val and "class_counts" in test:
        val_classes = list(val["class_counts"]["diagnosis"])
        test_classes = list(test["class_counts"])
        if set(val_classes) != set(test_classes):
            notes.append(
                f"Class taxonomies differ: validation uses {len(val_classes)} "
                f"diagnosis classes ({', '.join(val_classes)}), test labels use "
                f"{len(test_classes)} ({', '.join(test_classes)}). "
                "No mapping is assumed."
            )
    rows = train.get("annotation_count", 0) + val.get("annotation_count", 0)
    if rows < GUIDE_MIN_ROWS:
        notes.append(
            f"Annotation rows with the 4-class DENTEX taxonomy (training + "
            f"validation): {rows} < {GUIDE_MIN_ROWS} required by the project guide "
            "for the tabular dataset."
        )
    else:
        notes.append(
            f"{rows} annotation rows share the 4-class DENTEX taxonomy (training + "
            f"validation), above the guide's {GUIDE_MIN_ROWS}; they are not "
            "independent (several per image, no patient identifier)."
        )
    for subset, matches in report.get("identical_to_evaluation", {}).items():
        counts = [
            f"{len(names)} identical to {split}"
            for split, names in matches.items()
            if names
        ]
        if counts:
            notes.append(
                f"Training folder {subset}: {', '.join(counts)} image(s); never train "
                "on them (convert_to_yolo --exclude-identical-to)."
            )
    for key in ("validation_archive", "test_archive", "training_archive"):
        if report.get(key, {}).get("junk_entries"):
            notes.append(f"{key} contains junk entries to exclude from any pipeline.")
    return notes


def _audit_coco_doc(
    doc: Any, sizes: dict[str, tuple[int, int]] | None
) -> dict[str, Any]:
    if detect_format(doc) == "coco-triple":
        return audit_coco_triple(doc, sizes)
    keys = sorted(doc) if isinstance(doc, dict) else []
    return {"format": detect_format(doc), "top_level_keys": keys}


def audit_dentex(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Audit the three expected DENTEX inputs under ``root``; report missing ones."""
    inputs = {
        name: {
            "path": str(root / name),
            "exists": (root / name).is_file(),
            "size_mb": (
                round((root / name).stat().st_size / 1e6, 1)
                if (root / name).is_file()
                else None
            ),
        }
        for name in (*EXPECTED_FILES, TRAIN_ZIP)
    }
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(root),
        "disclaimer": DISCLAIMER,
        "inputs": inputs,
        "missing_inputs": [n for n in EXPECTED_FILES if not inputs[n]["exists"]],
    }
    val_sizes = None
    if inputs[VALIDATION_ZIP]["exists"]:
        with zipfile.ZipFile(root / VALIDATION_ZIP) as archive:
            report["validation_archive"] = summarize_zip(archive)
            val_sizes = {
                PurePosixPath(n).name: s for n, s in zip_png_sizes(archive).items()
            }
    if inputs[VALIDATION_JSON]["exists"]:
        doc = json.loads((root / VALIDATION_JSON).read_text(encoding="utf-8"))
        report["validation_annotations"] = _audit_coco_doc(doc, val_sizes)
    if inputs[TEST_ZIP]["exists"]:
        with zipfile.ZipFile(root / TEST_ZIP) as archive:
            report["test_archive"] = summarize_zip(archive)
            report["test_annotations"] = audit_labelme_zip(archive)
    if inputs[TRAIN_ZIP]["exists"]:
        references = {}
        for split, name in (("validation", VALIDATION_ZIP), ("test", TEST_ZIP)):
            if inputs[name]["exists"]:
                with zipfile.ZipFile(root / name) as archive:
                    references[split] = png_fingerprints(archive)
        with zipfile.ZipFile(root / TRAIN_ZIP) as archive:
            report["training_archive"] = summarize_zip(archive)
            sizes = zip_png_sizes(archive, TRAIN_IMAGES_PREFIX)
            report["training_annotations"] = (
                _audit_coco_doc(
                    json.loads(archive.read(TRAIN_JSON_MEMBER)),
                    {PurePosixPath(n).name: s for n, s in sizes.items()},
                )
                if TRAIN_JSON_MEMBER in archive.namelist()
                else {"format": "missing", "top_level_keys": []}
            )
            report["identical_to_evaluation"] = identical_images(archive, references)
    report["warnings"] = _warnings(report)
    return report


def _table(headers: list[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


def _issue_lines(issues: dict[str, Any]) -> list[str]:
    lines = []
    for key, value in issues.items():
        if isinstance(value, list):
            shown = ", ".join(map(str, value[:10])) + (" …" if len(value) > 10 else "")
            lines.append(f"- {key}: {len(value)}" + (f" ({shown})" if value else ""))
        else:
            lines.append(f"- {key}: {value}")
    return lines + [""]


def _fmt_stats(stats: dict[str, float]) -> str:
    return ", ".join(f"{k} {v}" for k, v in stats.items()) or "n/a"


def _coco_section(title: str, audit: dict[str, Any]) -> list[str]:
    out = [f"## {title}", "", f"- Format: {audit['format']}"]
    if "class_counts" not in audit:
        return out + [f"- Top-level keys: {audit['top_level_keys']}", ""]
    out += [
        f"- Images: {audit['image_count']}, annotations: {audit['annotation_count']}",
        f"- Annotations per image: {_fmt_stats(audit['annotations_per_image'])}",
        f"- Image sizes: {audit['image_sizes']['distinct']} distinct; "
        f"most common {audit['image_sizes']['most_common'][:3]}",
        "",
    ]
    for level, counts in audit["class_counts"].items():
        out += [f"### Category level: {level}", ""]
        out += _table(["Class", "Annotations"], counts.items())
    return out + ["### Integrity checks", ""] + _issue_lines(audit["issues"])


def render_markdown(report: dict[str, Any]) -> str:
    """Render the audit report as a human-readable Markdown summary."""
    out = [
        "# DENTEX dataset audit",
        "",
        f"Generated: {report['generated_at']} — root: `{report['root']}`",
        "",
        f"> {report['disclaimer']}",
        "",
        "## Inputs",
        "",
    ]
    out += _table(
        ["File", "Present", "Size (MB)"],
        [
            [
                name,
                (
                    "yes"
                    if info["exists"]
                    else "**MISSING**" if name in EXPECTED_FILES else "no (optional)"
                ),
                info["size_mb"],
            ]
            for name, info in report["inputs"].items()
        ],
    )
    for key, name in (
        ("validation_archive", VALIDATION_ZIP),
        ("test_archive", TEST_ZIP),
        ("training_archive", TRAIN_ZIP),
    ):
        if key in report:
            arc = report[key]
            out += [
                f"## Archive `{name}`",
                "",
                f"- Files: {arc['file_count']} "
                f"({arc['uncompressed_mb']} MB uncompressed)",
                f"- Extensions: {arc['extensions']}",
                f"- Junk entries: {arc['junk_entries'] or 'none'}",
                f"- Duplicate-content groups: {len(arc['duplicate_groups'])} "
                f"{arc['duplicate_groups'][:2]}",
                "",
            ]
            out += _table(["Directory", "Files"], arc["files_per_directory"].items())
    for key, title in (
        ("training_annotations", f"Training annotations (`{TRAIN_JSON_MEMBER}`)"),
        ("validation_annotations", "Validation annotations (`validation_triple.json`)"),
    ):
        if report.get(key):
            out += _coco_section(title, report[key])
    identical = report.get("identical_to_evaluation")
    if identical:
        splits = sorted({split for matches in identical.values() for split in matches})
        out += [
            "## Training images identical to evaluation images",
            "",
            "Same CRC32 and size (identical bytes); re-encoded near-duplicates are "
            "not detected.",
            "",
        ]
        out += _table(
            ["Training folder", *splits, "Examples"],
            [
                [
                    subset,
                    *(len(matches.get(split, [])) for split in splits),
                    "; ".join(n for names in matches.values() for n in names[:2]),
                ]
                for subset, matches in identical.items()
            ],
        )
    test = report.get("test_annotations")
    if test:
        out += [
            "## Test annotations (LabelMe files in `test_data.zip`)",
            "",
            f"- Format: {test['format']}, label pattern `{test['label_pattern']}`",
            f"- Label files: {test['label_file_count']}, "
            f"images: {test['image_count']}, "
            f"shapes: {test['shape_count']} {test['shape_types']}",
            f"- Shapes per image: {_fmt_stats(test['shapes_per_image'])}",
            f"- Image sizes: {test['image_sizes']['distinct']} distinct; "
            f"most common {test['image_sizes']['most_common'][:3]}",
            "",
        ]
        out += _table(
            ["Label", "Indicative gloss (to confirm)", "Shapes"],
            [
                [k, test["class_glossary"][k], n]
                for k, n in test["class_counts"].items()
            ],
        )
        out += ["### Integrity checks", ""] + _issue_lines(test["issues"])
    out += ["## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 1 when an expected input is missing."""
    parser = argparse.ArgumentParser(description="Audit local DENTEX archives.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--json", type=Path, default=Path("reports/dentex_audit.json"))
    parser.add_argument(
        "--markdown", type=Path, default=Path("reports/dentex_audit.md")
    )
    args = parser.parse_args(argv)
    report = audit_dentex(args.root)
    outputs = {
        args.json: json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        args.markdown: render_markdown(report),
    }
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Audit written to {args.json} and {args.markdown}")
    for name in report["missing_inputs"]:
        print(f"MISSING: {args.root / name}")
    return 1 if report["missing_inputs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
