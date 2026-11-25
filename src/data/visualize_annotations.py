"""Draw DENTEX ground-truth annotations on a radiograph read from the archives.

The overlay shows the dataset's own annotations for visual quality checks. It is
neither a model prediction nor a diagnosis.

Example::

    python -m src.data.visualize_annotations --split validation --image val_15.png
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageFont

from src.data.audit_dentex import (
    DEFAULT_ROOT,
    TEST_ZIP,
    VALIDATION_JSON,
    VALIDATION_ZIP,
    Shape,
    coco_shapes,
    is_junk,
    labelme_shapes,
)

PALETTE = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
)
# Pillow's default font has no Turkish glyphs; fold them to ASCII for display only.
TURKISH_TO_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def draw_shapes(
    image: Image.Image, shapes: list[Shape], line_width: int = 3
) -> Image.Image:
    """Return an RGB copy of ``image`` with each polygon, its box and label drawn."""
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    text_size = max(12, canvas.height // 50)
    font = ImageFont.load_default(size=text_size)
    colors: dict[str, tuple[int, int, int]] = {}
    for shape in shapes:
        color = colors.setdefault(shape["label"], PALETTE[len(colors) % len(PALETTE)])
        xs, ys = zip(*shape["points"])
        draw.polygon(shape["points"], outline=color, width=line_width)
        draw.rectangle((min(xs), min(ys), max(xs), max(ys)), outline=color, width=1)
        text = (
            shape["label"]
            if shape["tooth"] is None
            else f"{shape['label']} {shape['tooth']}"
        )
        draw.text(
            (min(xs), max(0, min(ys) - text_size - 2)),
            text.translate(TURKISH_TO_ASCII),
            fill=color,
            font=font,
        )
    return canvas


def _member(archive: zipfile.ZipFile, file_name: str) -> str:
    for name in archive.namelist():
        if PurePosixPath(name).name == file_name and not is_junk(name):
            return name
    raise KeyError(f"{file_name} not found in {archive.filename}")


def load_annotated_image(
    root: Path, split: str, image_name: str
) -> tuple[Image.Image, list[Shape]]:
    """Load one radiograph and its annotations (split: validation or test)."""
    stem = PurePosixPath(image_name).stem
    if split == "validation":
        doc = json.loads((root / VALIDATION_JSON).read_text(encoding="utf-8"))
        shapes = coco_shapes(doc, f"{stem}.png")
    with zipfile.ZipFile(
        root / (VALIDATION_ZIP if split == "validation" else TEST_ZIP)
    ) as archive:
        image = Image.open(io.BytesIO(archive.read(_member(archive, f"{stem}.png"))))
        if split == "test":
            shapes = labelme_shapes(
                json.loads(archive.read(_member(archive, f"{stem}.json")))
            )
    return image, shapes


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: write an annotated PNG and print where it went."""
    parser = argparse.ArgumentParser(
        description="Overlay DENTEX annotations on an image."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--image", required=True, help="e.g. val_15.png or test_1.png")
    parser.add_argument(
        "--output", type=Path, help="default: reports/figures/<stem>_annotated.png"
    )
    args = parser.parse_args(argv)
    image, shapes = load_annotated_image(args.root, args.split, args.image)
    output = (
        args.output
        or Path("reports/figures") / f"{PurePosixPath(args.image).stem}_annotated.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    draw_shapes(image, shapes).save(output)
    print(f"{len(shapes)} annotations drawn -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
