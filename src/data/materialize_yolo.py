"""Write a YOLO dataset for selected radiographs, read straight from the ZIP archives.

Layout (a folder, or a .zip archive with the same layout)::

    images/{train,dev,benchmark}/<name>.png
    labels/{train,dev,benchmark}/<name>.txt
    dataset_manifest.json

Ultralytics finds a label by replacing /images/ with /labels/ in the image path.
PNG bytes are copied unchanged. ``benchmark`` is the official DENTEX validation
set (final evaluation only). The official test set is never materialised.

Examples::

    python -m src.data.materialize_yolo --dry-run
    python -m src.data.materialize_yolo --smoke --output data/processed/yolo_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

PARTITIONS = ("train", "dev", "benchmark")
DEFAULT_MIN_FREE_GB = 3.0  # used when configs/dataset.yaml has no storage section


def plan(
    config: dict[str, Any], root: Path = Path("."), limits: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """List what to write: one entry per radiograph and partition.

    ``limits`` caps the number of radiographs per partition (smoke subsets),
    choosing first one image per class, then file-name order.
    """
    classes = config["classes"]
    training, benchmark = config["training"], config["benchmark"]
    entries = []
    for partition in ("train", "dev"):
        manifest = root / config["split"]["output_dir"] / f"{partition}_manifest.csv"
        with manifest.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                entries.append(
                    {
                        "partition": partition,
                        "file_name": row["file_name"],
                        "archive": root / training["archive"],
                        "member": row["archive_member"],
                        "label": root / training["yolo_dir"] / row["label_file"],
                        "classes": {c for c in classes if int(row[f"n_{c}"]) > 0},
                    }
                )
    seen: dict[str, dict[str, Any]] = {}
    with (root / benchmark["yolo_dir"] / "manifest.csv").open(
        encoding="utf-8"
    ) as handle:
        for row in csv.DictReader(handle):
            entry = seen.setdefault(
                row["file_name"],
                {
                    "partition": "benchmark",
                    "file_name": row["file_name"],
                    "archive": root / benchmark["archive"],
                    "member": benchmark["images_prefix"] + row["file_name"],
                    "label": root / benchmark["yolo_dir"] / row["label_file"],
                    "classes": set(),
                },
            )
            entry["classes"].add(row["class_name"])
    entries += sorted(seen.values(), key=lambda e: e["file_name"])
    return _subset(entries, limits, classes) if limits is not None else entries


def _subset(
    entries: list[dict[str, Any]], limits: dict[str, int], classes: list[str]
) -> list[dict[str, Any]]:
    chosen = []
    for partition in PARTITIONS:
        pool = sorted(
            (e for e in entries if e["partition"] == partition),
            key=lambda e: e["file_name"],
        )
        limit = limits.get(partition, 0)
        picked: list[dict[str, Any]] = []
        for c in classes:  # one radiograph per class first, so all classes appear
            first = next(
                (e for e in pool if c in e["classes"] and e not in picked), None
            )
            if first is not None and len(picked) < limit:
                picked.append(first)
        picked += [e for e in pool if e not in picked][: max(0, limit - len(picked))]
        chosen += sorted(picked, key=lambda e: e["file_name"])
    return chosen


def estimate_bytes(entries: list[dict[str, Any]]) -> int:
    """Uncompressed size of the images to copy, from the ZIP directories."""
    total = 0
    by_archive: dict[Path, list[str]] = defaultdict(list)
    for entry in entries:
        by_archive[entry["archive"]].append(entry["member"])
    for path, members in by_archive.items():
        with zipfile.ZipFile(path) as archive:
            total += sum(archive.getinfo(m).file_size for m in members)
    return total + sum(Path(e["label"]).stat().st_size for e in entries)


def materialize(
    entries: list[dict[str, Any]],
    destination: Path,
    extra_files: dict[str, Path] | None = None,
    manifest: dict[str, Any] | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    """Copy images and labels to ``destination`` (folder or .zip); return a summary.

    Refuses a non-empty folder or an existing archive. ``extra_files`` maps
    archive names to local files added as-is (code and configs of a bundle);
    ``prefix`` is prepended to the image, label and manifest paths.
    """
    if destination.exists() and (destination.is_file() or any(destination.iterdir())):
        raise FileExistsError(f"{destination} already exists; remove it to re-run")
    counts = {p: sum(e["partition"] == p for e in entries) for p in PARTITIONS}
    summary = {"radiographs": counts, "files": len(entries) * 2, **(manifest or {})}
    as_zip = destination.suffix == ".zip"
    if as_zip:
        destination.parent.mkdir(parents=True, exist_ok=True)
        writer = zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED)
    by_archive: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_archive[entry["archive"]].append(entry)

    def put(name: str, data: bytes) -> None:
        if as_zip:
            writer.writestr(name, data)
        else:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    try:
        for path, group in sorted(by_archive.items()):
            with zipfile.ZipFile(path) as archive:
                for entry in group:
                    stem = Path(entry["file_name"]).stem
                    put(
                        f"{prefix}images/{entry['partition']}/{entry['file_name']}",
                        archive.read(entry["member"]),
                    )
                    put(
                        f"{prefix}labels/{entry['partition']}/{stem}.txt",
                        Path(entry["label"]).read_bytes(),
                    )
        for name, source in sorted((extra_files or {}).items()):
            put(name, Path(source).read_bytes())
        put(
            f"{prefix}dataset_manifest.json",
            (json.dumps(summary, indent=2) + "\n").encode("utf-8"),
        )
    finally:
        if as_zip:
            writer.close()
    return summary


def disk_check(
    destination: Path, needed_bytes: int, margin_gb: float
) -> tuple[bool, str]:
    """Whether ``needed_bytes`` plus a safety margin fit where ``destination`` goes."""
    parent = destination if destination.is_dir() else destination.parent
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    need = needed_bytes + margin_gb * 1e9
    message = (
        f"needs {needed_bytes / 1e9:.2f} GB (+{margin_gb} GB margin), "
        f"{free / 1e9:.2f} GB free"
    )
    return free >= need, message


def main(argv: list[str] | None = None) -> int:
    """CLI: plan (``--dry-run``) or write the dataset; 1 when disk space is short."""
    parser = argparse.ArgumentParser(description="Materialise the YOLO dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument(
        "--yolo-config", type=Path, default=Path("configs/yolo_baseline.yaml")
    )
    parser.add_argument(
        "--output", type=Path, help="folder or .zip (default from config)"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="small deterministic subset"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report sizes, write nothing"
    )
    parser.add_argument(
        "--margin-gb",
        type=float,
        help="free space to keep (default: storage.min_free_gb)",
    )
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    yolo = yaml.safe_load(args.yolo_config.read_text(encoding="utf-8"))
    margin = args.margin_gb
    if margin is None:
        margin = config.get("storage", {}).get("min_free_gb", DEFAULT_MIN_FREE_GB)
    limits = {"benchmark": 0, **yolo["smoke"]["images"]} if args.smoke else None
    entries = plan(config, limits=limits)
    output = args.output or Path(
        yolo["smoke"]["dataset_dir"] if args.smoke else yolo["dataset_dir"]
    )
    needed = estimate_bytes(entries)
    fits, message = disk_check(output, needed, margin)
    counts = {p: sum(e["partition"] == p for e in entries) for p in PARTITIONS}
    print(f"{output}: {counts} radiographs; {message}")
    if args.dry_run:
        return 0
    if not fits:
        print("REFUSED: not enough free disk space")
        return 1
    materialize(entries, output)
    print(f"written {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
