"""Build the tooth numbering dataset (32 FDI classes) from DENTEX.

Source: the ``quadrant_enumeration`` subset, where every tooth is annotated. It
shares radiographs with our evaluation data, so each image is compared (dHash) with:

- the official validation and test sets: a match is left out;
- the Dev partition of the anomaly detector: a match goes to ``dev``;
- everything else goes to ``train``.

Images are written as reduced JPEG copies; labels are relative, so they still fit.

Example::

    python -m src.data.teeth_dataset --bundle build/teeth_dataset.zip
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from PIL import Image

from src.data.convert_to_yolo import yolo_box
from src.data.materialize_yolo import disk_check
from src.data.split_dataset import _png_members
from src.data.zip_images import dhash, hamming, map_zip_images

BUNDLE_CONFIGS = ("configs/teeth_dataset.yaml", "configs/yolo_experiments.yaml")
BYTES_PER_IMAGE = 1_000_000  # generous estimate for one reduced JPEG and its label


def reduce_image(
    image: Image.Image, hash_size: int, max_side: int, quality: int
) -> tuple[int, bytes]:
    """dHash of the original, and a reduced greyscale JPEG copy."""
    value = dhash(image, hash_size)
    small = image.convert("L")
    small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=quality)
    return value, buffer.getvalue()


def label_lines(
    document: dict[str, Any], classes: list[str]
) -> tuple[dict[str, list[str]], int]:
    """YOLO label lines by file name, and the number of unusable boxes left out."""
    quadrants = {c["id"]: str(c["name"]) for c in document["categories_1"]}
    teeth = {c["id"]: str(c["name"]) for c in document["categories_2"]}
    images = {i["id"]: i for i in document["images"]}
    lines: dict[str, list[str]] = {i["file_name"]: [] for i in images.values()}
    skipped = 0
    for box in document["annotations"]:
        image = images[box["image_id"]]
        fdi = quadrants[box["category_id_1"]] + teeth[box["category_id_2"]]
        try:
            values = yolo_box(box["bbox"], image["width"], image["height"])
        except ValueError:
            skipped += 1
            continue
        numbers = " ".join(f"{v:.6f}" for v in values)
        lines[image["file_name"]].append(f"{classes.index(fdi)} {numbers}")
    return lines, skipped


def build(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    """Write images, labels and the fingerprint; returns the summary."""
    output = root / config["split"]["output_dir"]
    if output.exists():
        raise FileExistsError(f"{output} already exists; remove it to re-run")
    detection = yaml.safe_load(
        (root / config["detection_config"]).read_text(encoding="utf-8")
    )
    near = detection["near_duplicates"]
    workers, limit = near.get("workers", 1), near["max_hamming"]
    source, settings = config["training"], config["images"]
    archive = root / source["archive"]
    with zipfile.ZipFile(archive) as handle:
        document = json.loads(handle.read(source["annotations_member"]))
    lines, skipped = label_lines(document, config["classes"])
    members = {
        PurePosixPath(m).name: m for m in _png_members(archive, source["images_prefix"])
    }

    fits, message = disk_check(
        output, len(lines) * BYTES_PER_IMAGE, detection["storage"]["min_free_gb"]
    )
    if not fits:
        raise RuntimeError(f"not enough free disk space: {message}")

    hasher = functools.partial(dhash, hash_size=near["hash_size"])
    official = {
        value
        for path in detection["leakage_references"].values()
        for value in map_zip_images(
            root / path, sorted(_png_members(root / path)), hasher, workers
        ).values()
    }
    manifest = root / detection["split"]["output_dir"] / "dev_manifest.csv"
    with manifest.open(encoding="utf-8") as handle:
        dev = {int(row["dhash"], 16) for row in csv.DictReader(handle)}

    reducer = functools.partial(
        reduce_image,
        hash_size=near["hash_size"],
        max_side=settings["max_side"],
        quality=settings["jpeg_quality"],
    )
    reduced = map_zip_images(
        archive, [members[n] for n in sorted(lines)], reducer, workers
    )

    counts: Counter = Counter()
    seen: set[int] = set()
    digest = hashlib.sha256()
    for name in sorted(lines):
        value, data = reduced[members[name]]
        if any(hamming(value, other) <= limit for other in official):
            counts["excluded_official"] += 1
            continue
        if value in seen or not lines[name]:
            counts["excluded_duplicate_or_empty"] += 1
            continue
        seen.add(value)
        near_dev = any(hamming(value, other) <= limit for other in dev)
        partition = "dev" if near_dev else "train"
        counts[partition] += 1
        counts[f"{partition}_teeth"] += len(lines[name])
        label = "\n".join(lines[name]) + "\n"
        stem = PurePosixPath(name).stem
        for kind, suffix, content in (
            ("images", ".jpg", data),
            ("labels", ".txt", label.encode()),
        ):
            target = output / kind / partition / f"{stem}{suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        digest.update(f"{partition}/{name} {value:x}\n{label}".encode())
    summary = {
        "dataset_version": f"dentex-teeth-{digest.hexdigest()[:12]}",
        "split_sha256": digest.hexdigest(),
        **counts,
        "unusable_boxes": skipped,
    }
    (output / "dataset_fingerprint.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def bundle(config: dict[str, Any], destination: Path, root: Path = Path(".")) -> None:
    """Zip the dataset and its configs, with paths relative to the repository."""
    files = sorted((root / config["split"]["output_dir"]).rglob("*"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x") as archive:  # never overwrites
        for path in [*files, *(root / name for name in BUNDLE_CONFIGS)]:
            if path.is_file():
                archive.write(path, path.relative_to(root))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build the tooth numbering dataset.")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/teeth_dataset.yaml")
    )
    parser.add_argument("--bundle", type=Path, help="also write a .zip for Kaggle")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(json.dumps(build(config), indent=2))
    if args.bundle:
        bundle(config, args.bundle)
        print(f"written {args.bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
