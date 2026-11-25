"""Build a per-image inventory and per-label statistics of the local DENTEX splits.

Outputs (default ``reports/``)::

    dataset_inventory.csv      one row per image (training if present, validation, test)
    annotation_statistics.csv  one row per (split, label): counts and box geometry
    class_distribution.png     annotation counts per label, one panel per split

Only facts present in the files are reported. DENTEX ships no patient
identifier and no acquisition metadata (device, date, age, sex), so none
appears here. Training covers only the diagnosis-labelled subset. Training and
validation share 4 classes; test uses different labels (see
``docs/10-DATASET-TAXONOMY.md``): labels are kept verbatim, never mapped.

Example::

    python -m src.data.build_inventory
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.data.audit_dentex import (
    DEFAULT_ROOT,
    EXPECTED_FILES,
    TEST_ZIP,
    TRAIN_IMAGES_PREFIX,
    TRAIN_JSON_MEMBER,
    TRAIN_ZIP,
    VALIDATION_JSON,
    VALIDATION_ZIP,
    Shape,
    coco_shapes,
    is_junk,
    labelme_shapes,
    zip_png_sizes,
)
from src.data.visualize_annotations import TURKISH_TO_ASCII

TAXONOMIES = {
    "training": "dentex-4-diagnoses",
    "validation": "dentex-4-diagnoses",
    "test": "turkish-8-labels",
}
PANEL_TITLES = {
    "training": "Training: 4 DENTEX diagnosis classes",
    "validation": "Validation: 4 DENTEX diagnosis classes",
    "test": "Test: 8 Turkish labels (different taxonomy)",
}
INVENTORY_FIELDS = (
    "split",
    "file_name",
    "archive_member",
    "in_archive",
    "in_annotations",
    "png_width",
    "png_height",
    "annotated_width",
    "annotated_height",
    "annotation_count",
    "labels",
    "taxonomy",
    "annotation_format",
    "source_image_id",
    "annotation_tool_version",
)
STATISTICS_FIELDS = (
    "split",
    "taxonomy",
    "label",
    "annotations",
    "share_of_split",
    "images",
    "distinct_teeth",
    "median_box_width_px",
    "median_box_height_px",
    "median_box_area_fraction",
    "median_polygon_vertices",
)
# Light-mode reference palette (dataviz skill): surface, ink, muted ink, series 1.
SURFACE, INK, MUTED, BAR = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6"


def _rows_for_image(
    split: str,
    file_name: str,
    member: tuple[str, tuple[int, int]] | None,
    shapes: list[Shape],
    annotated_size: tuple[int, int] | None,
    meta: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the inventory row of one image and one geometry row per shape."""
    png_size = member[1] if member else None
    width, height = png_size or annotated_size or (0, 0)
    image_row = {
        "split": split,
        "file_name": file_name,
        "archive_member": member[0] if member else "",
        "in_archive": member is not None,
        "in_annotations": annotated_size is not None,
        "png_width": png_size[0] if png_size else "",
        "png_height": png_size[1] if png_size else "",
        "annotated_width": annotated_size[0] if annotated_size else "",
        "annotated_height": annotated_size[1] if annotated_size else "",
        "annotation_count": len(shapes),
        "labels": ";".join(
            f"{label}:{n}"
            for label, n in sorted(Counter(s["label"] for s in shapes).items())
        ),
        "taxonomy": TAXONOMIES[split],
        **meta,
    }
    shape_rows = []
    for shape in shapes:
        xs, ys = zip(*shape["points"])
        box_w, box_h = max(xs) - min(xs), max(ys) - min(ys)
        shape_rows.append(
            {
                "split": split,
                "file_name": file_name,
                "label": shape["label"],
                "tooth": shape["tooth"],
                "box_width": box_w,
                "box_height": box_h,
                "box_area_fraction": box_w * box_h / (width * height) if width else 0.0,
                "vertices": len(shape["points"]),
            }
        )
    return image_row, shape_rows


def _add_coco_split(
    split: str,
    doc: dict[str, Any],
    png_sizes: dict[str, tuple[int, int]],
    image_rows: list[dict[str, Any]],
    shape_rows: list[dict[str, Any]],
) -> None:
    """Append the rows of a COCO-triple split (annotations + archive images)."""
    listed = {img["file_name"]: img for img in doc["images"]}
    members = {PurePosixPath(n).name: (n, size) for n, size in png_sizes.items()}
    for name in sorted(listed.keys() | members.keys()):
        img = listed.get(name)
        meta = {
            "annotation_format": "coco-triple" if img else "",
            "source_image_id": img["id"] if img else "",
            "annotation_tool_version": "",
        }
        row, shapes = _rows_for_image(
            split,
            name,
            members.get(name),
            coco_shapes(doc, name) if img else [],
            (img["width"], img["height"]) if img else None,
            meta,
        )
        image_rows.append(row)
        shape_rows += shapes


def collect(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (one row per image, one row per annotation) for every split."""
    missing = [name for name in EXPECTED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing DENTEX inputs in {root}: {', '.join(missing)}"
        )
    image_rows: list[dict[str, Any]] = []
    shape_rows: list[dict[str, Any]] = []

    if (root / TRAIN_ZIP).is_file():
        with zipfile.ZipFile(root / TRAIN_ZIP) as archive:
            doc = json.loads(archive.read(TRAIN_JSON_MEMBER))
            sizes = zip_png_sizes(archive, TRAIN_IMAGES_PREFIX)
        _add_coco_split("training", doc, sizes, image_rows, shape_rows)
    doc = json.loads((root / VALIDATION_JSON).read_text(encoding="utf-8"))
    with zipfile.ZipFile(root / VALIDATION_ZIP) as archive:
        sizes = zip_png_sizes(archive)
    _add_coco_split("validation", doc, sizes, image_rows, shape_rows)

    with zipfile.ZipFile(root / TEST_ZIP) as archive:
        members = {
            PurePosixPath(n).stem: (n, s) for n, s in zip_png_sizes(archive).items()
        }
        label_docs = {
            PurePosixPath(n).stem: json.loads(archive.read(n))
            for n in archive.namelist()
            if n.lower().endswith(".json") and not is_junk(n)
        }
    for stem in sorted(members.keys() | label_docs.keys()):
        label_doc = label_docs.get(stem)
        member = members.get(stem)
        meta = {
            "annotation_format": "labelme" if label_doc else "",
            "source_image_id": "",
            "annotation_tool_version": (
                label_doc.get("version", "") if label_doc else ""
            ),
        }
        row, shapes = _rows_for_image(
            "test",
            PurePosixPath(member[0]).name if member else f"{stem}.png",
            member,
            labelme_shapes(label_doc) if label_doc else [],
            (label_doc["imageWidth"], label_doc["imageHeight"]) if label_doc else None,
            meta,
        )
        image_rows.append(row)
        shape_rows += shapes
    return image_rows, shape_rows


def _median(values: list[float], digits: int) -> float:
    return round(float(statistics.median(values)), digits)


def annotation_statistics(shape_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate annotation rows per (split, label), most frequent label first."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in shape_rows:
        groups[(row["split"], row["label"])].append(row)
    totals = Counter(row["split"] for row in shape_rows)
    ordered = sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]), kv[0][1]))
    return [
        {
            "split": split,
            "taxonomy": TAXONOMIES[split],
            "label": label,
            "annotations": len(rows),
            "share_of_split": round(len(rows) / totals[split], 4),
            "images": len({r["file_name"] for r in rows}),
            "distinct_teeth": len({r["tooth"] for r in rows if r["tooth"] is not None}),
            "median_box_width_px": _median([r["box_width"] for r in rows], 1),
            "median_box_height_px": _median([r["box_height"] for r in rows], 1),
            "median_box_area_fraction": _median(
                [r["box_area_fraction"] for r in rows], 5
            ),
            "median_polygon_vertices": _median([r["vertices"] for r in rows], 1),
        }
        for (split, label), rows in ordered
    ]


def plot_class_distribution(
    stats: list[dict[str, Any]],
    output: Path,
    panels: list[tuple[str, str]] | None = None,
    notes: tuple[str, ...] | None = None,
) -> None:
    """Draw annotation counts per label as horizontal bars, one panel per split.

    ``panels`` lists (split key, panel title), defaulting to the DENTEX splits;
    each panel has its own scale. ``notes`` replaces the footnotes.
    """
    title_font = ImageFont.load_default(size=20)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    width, label_w, bar, gap = 900, 190, 22, 10
    titles = dict(
        panels or [(s, PANEL_TITLES[s]) for s in ("training", "validation", "test")]
    )
    panels = [(split, [r for r in stats if r["split"] == split]) for split in titles]
    panels = [(split, rows) for split, rows in panels if rows]
    height = 140 + sum(54 + len(rows) * (bar + gap) for _, rows in panels)
    image = Image.new("RGB", (width, height), SURFACE)
    draw = ImageDraw.Draw(image)
    draw.text((24, 20), "DENTEX annotations per label", font=title_font, fill=INK)
    x0, y = 24 + label_w, 66
    max_len = width - x0 - 80
    for split, rows in panels:
        total = sum(r["annotations"] for r in rows)
        draw.text((24, y), f"{titles[split]}  ·  n = {total}", font=font, fill=INK)
        y += 32
        top = max(r["annotations"] for r in rows)
        for row in rows:
            length = max(2, round(max_len * row["annotations"] / top))
            middle = y + bar / 2
            label = row["label"].translate(TURKISH_TO_ASCII)
            draw.text((x0 - 10, middle), label, font=font, fill=MUTED, anchor="rm")
            draw.rounded_rectangle(
                (x0, y, x0 + length, y + bar),
                radius=4,
                fill=BAR,
                corners=(False, True, True, False),
            )
            draw.text(
                (x0 + length + 8, middle),
                str(row["annotations"]),
                font=font,
                fill=INK,
                anchor="lm",
            )
            y += bar + gap
        y += 22
    notes = notes or (
        "Each panel has its own scale: "
        "the two taxonomies differ and are not comparable.",
        "Turkish letters are shown without diacritics. "
        "Source: annotation_statistics.csv",
    )
    for offset, note in enumerate(notes):
        draw.text((24, y + offset * 20), note, font=small, fill=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_inventory(root: Path, output_dir: Path) -> dict[str, Path]:
    """Write the inventory, the statistics and the chart; return their paths."""
    image_rows, shape_rows = collect(root)
    stats = annotation_statistics(shape_rows)
    paths = {
        "inventory": output_dir / "dataset_inventory.csv",
        "statistics": output_dir / "annotation_statistics.csv",
        "chart": output_dir / "class_distribution.png",
    }
    _write_csv(paths["inventory"], INVENTORY_FIELDS, image_rows)
    _write_csv(paths["statistics"], STATISTICS_FIELDS, stats)
    plot_class_distribution(stats, paths["chart"])
    return paths


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 1 when an expected input is missing."""
    parser = argparse.ArgumentParser(description="Build the DENTEX dataset inventory.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    try:
        paths = build_inventory(args.root, args.output_dir)
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        return 1
    for path in paths.values():
        print(f"written {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
