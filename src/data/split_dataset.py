"""Split the retained DENTEX training radiographs into training and development sets.

- The unit is the radiograph, never the annotation: all annotations of an
  image land in the same partition.
- Iterative multilabel stratification (Sechidis et al., 2011) on the presence
  of the four diagnosis classes keeps minority classes in both partitions.
- Exact duplicates (same CRC32 and size) and near-duplicates (dHash Hamming
  distance <= threshold) are grouped and assigned together, never deleted.
- Training images close to official validation or test images are reported
  for human review, not removed.
- DENTEX has no patient identifier: patient-level separation is NOT guaranteed.

The official validation set stays an independent benchmark and the official
test set is unused; neither takes part in this split.

Example::

    python -m src.data.split_dataset --config configs/dataset.yaml
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import platform
import random
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from src.data.audit_dentex import is_junk, zip_png_sizes
from src.data.build_inventory import plot_class_distribution
from src.data.zip_images import dhash, hamming, map_zip_images

PARTITIONS = ("train", "dev")
CLOSEST_REPORTED = 5  # closest non-duplicate pairs listed for optional human review
LIMITATIONS = [
    "No patient identifier exists in DENTEX: two radiographs of the same patient "
    "may sit in different partitions.",
    "Near-duplicates are detected with a global dHash: re-encoding, resizing and "
    "brightness or contrast changes are caught; crops above ~1 % or rotations "
    "above ~1 degree are not.",
    "The official validation set is a benchmark only; the official test set is "
    "unused until its taxonomy is reconciled.",
]


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate the dataset configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    split, near = config["split"], config["near_duplicates"]
    if not 0 < split["dev_fraction"] < 1:
        raise ValueError("split.dev_fraction must be between 0 and 1")
    if type(split["seed"]) is not int:
        raise ValueError("split.seed must be an integer")
    if not 0 <= near["max_hamming"] < near["hash_size"] ** 2:
        raise ValueError("near_duplicates.max_hamming is out of range")
    if len(set(config["classes"])) != len(config["classes"]):
        raise ValueError("classes must be unique")
    return config


def read_conversion_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Group the converter manifest (one row per annotation) by radiograph."""
    images: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image = images.setdefault(
                row["file_name"],
                {
                    "image_id": int(row["image_id"]),
                    "label_file": row["label_file"],
                    "counts": Counter(),
                },
            )
            image["counts"][row["class_name"]] += 1
    return images


class _Groups:
    """Union-find over file names: duplicates end up in the same group."""

    def __init__(self, names: list[str]) -> None:
        self.parent = {name: name for name in names}

    def find(self, name: str) -> str:
        while self.parent[name] != name:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def pair_distances(
    hashes_a: dict[str, int], hashes_b: dict[str, int] | None = None
) -> list[tuple[int, str, str]]:
    """(distance, a, b) for every pair, closest first.

    With one mapping, each unordered pair inside it is listed once.
    """
    if hashes_b is None:
        names = sorted(hashes_a)
        pairs = [
            (hamming(hashes_a[a], hashes_a[b]), a, b)
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        ]
    else:
        pairs = [
            (hamming(ha, hb), a, b)
            for a, ha in hashes_a.items()
            for b, hb in hashes_b.items()
        ]
    return sorted(pairs)


def stratify(
    groups: dict[str, Counter],
    sizes: dict[str, int],
    classes: list[str],
    dev_fraction: float,
    seed: int,
) -> dict[str, str]:
    """Iterative multilabel stratification of groups into train / dev.

    ``groups`` maps a group id to the number of its images containing each
    class; ``sizes`` to its number of images. The rarest remaining class is
    placed first, each of its groups going to the partition that most lacks
    that class (ties: most lacking overall, then train). Deterministic in seed.
    """
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    total = sum(sizes.values())
    share = {"train": 1 - dev_fraction, "dev": dev_fraction}
    wanted = {p: share[p] * total for p in PARTITIONS}
    wanted_class = {
        p: {c: share[p] * sum(g[c] for g in groups.values()) for c in classes}
        for p in PARTITIONS
    }
    assignment: dict[str, str] = {}

    def assign(group: str, partition: str) -> None:
        assignment[group] = partition
        wanted[partition] -= sizes[group]
        for c in classes:
            wanted_class[partition][c] -= groups[group][c]

    while len(assignment) < len(order):
        remaining = [g for g in order if g not in assignment]
        pending = {c: sum(groups[g][c] for g in remaining) for c in classes}
        present = [c for c in classes if pending[c] > 0]
        if not present:
            for group in remaining:
                assign(group, max(PARTITIONS, key=lambda p: (wanted[p], p == "train")))
            break
        rarest = min(present, key=lambda c: (pending[c], classes.index(c)))
        for group in [g for g in remaining if groups[g][rarest] > 0]:
            target = max(
                PARTITIONS,
                key=lambda p: (wanted_class[p][rarest], wanted[p], p == "train"),
            )
            assign(group, target)
    return assignment


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_lines(lines: list[str]) -> str:
    return _sha256_bytes("".join(line + "\n" for line in lines).encode("utf-8"))


def _distribution(
    rows: list[dict[str, Any]], classes: list[str]
) -> list[dict[str, Any]]:
    out = []
    for partition in PARTITIONS:
        part = [r for r in rows if r["partition"] == partition]
        annotations = sum(r["n_annotations"] for r in part) or 1
        for c in classes:
            n = sum(r[f"n_{c}"] for r in part)
            out.append(
                {
                    "partition": partition,
                    "class": c,
                    "images_with_class": sum(r[f"n_{c}"] > 0 for r in part),
                    "annotations": n,
                    "share_of_partition_annotations": round(n / annotations, 4),
                }
            )
    return out


def _png_members(path: Path, prefix: str = "") -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(path) as archive:
        return {
            info.filename: info
            for info in archive.infolist()
            if info.filename.startswith(prefix)
            and info.filename.lower().endswith(".png")
            and not is_junk(info.filename)
        }


def _content_key(info: zipfile.ZipInfo) -> tuple[int, int]:
    return info.CRC, info.file_size


def split_dataset(config: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    """Run the split and return rows and reports; writes nothing."""
    classes, train_cfg = config["classes"], config["training"]
    split_cfg, near_cfg = config["split"], config["near_duplicates"]
    threshold = near_cfg["max_hamming"]
    archive = root / train_cfg["archive"]
    images = read_conversion_manifest(root / train_cfg["yolo_dir"] / "manifest.csv")
    members = _png_members(archive, train_cfg["images_prefix"])
    by_name = {PurePosixPath(m).name: info for m, info in members.items()}
    missing = sorted(set(images) - by_name.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} manifest images not in archive: {missing[:3]}"
        )
    for name, image in images.items():
        unknown = set(image["counts"]) - set(classes)
        if unknown:
            raise ValueError(f"{name}: unknown classes {sorted(unknown)}")
    with zipfile.ZipFile(archive) as handle:
        sizes = zip_png_sizes(handle, train_cfg["images_prefix"])
    hasher = functools.partial(dhash, hash_size=near_cfg["hash_size"])
    workers = near_cfg.get("workers", 1)
    names = sorted(images)
    hashed = map_zip_images(
        archive, [by_name[n].filename for n in names], hasher, workers
    )
    hashes = {PurePosixPath(m).name: h for m, h in hashed.items()}

    # Exact and near-duplicates inside the retained images share a group.
    union = _Groups(names)
    first_with_content: dict[tuple[int, int], str] = {}
    for n in names:
        key = _content_key(by_name[n])
        union.union(first_with_content.setdefault(key, n), n)
    internal = pair_distances(hashes)
    for distance, a, b in internal:
        if distance > threshold:
            break
        union.union(a, b)
    group_of = {n: union.find(n) for n in names}
    group_counts: dict[str, Counter] = {}
    group_sizes: Counter = Counter()
    for n in names:
        group_sizes[group_of[n]] += 1
        present = {c: 1 for c in classes if images[n]["counts"][c] > 0}
        group_counts.setdefault(group_of[n], Counter()).update(present)
    assignment = stratify(
        group_counts, group_sizes, classes, split_cfg["dev_fraction"], split_cfg["seed"]
    )

    rows = []
    for n in names:
        info, counts = by_name[n], images[n]["counts"]
        width, height = sizes[info.filename]
        rows.append(
            {
                "file_name": n,
                "partition": assignment[group_of[n]],
                "group_id": group_of[n],
                "image_id": images[n]["image_id"],
                "archive_member": info.filename,
                "label_file": images[n]["label_file"],
                "width": width,
                "height": height,
                "n_annotations": sum(counts.values()),
                **{f"n_{c}": counts[c] for c in classes},
                "crc32": f"{info.CRC:08x}",
                "size_bytes": info.file_size,
                "dhash": f"{hashes[n]:0{near_cfg['hash_size'] ** 2 // 4}x}",
            }
        )

    # Leakage against the official evaluation sets: exact, near, closest.
    references: dict[str, dict[str, Any]] = {}
    for split, rel in config["leakage_references"].items():
        ref_members = _png_members(root / rel)
        ref_hashes = map_zip_images(root / rel, sorted(ref_members), hasher, workers)
        ref_exact = {_content_key(i): m for m, i in ref_members.items()}
        pairs = pair_distances(hashes, ref_hashes)
        references[split] = {
            "exact": sorted(
                {"training": n, "reference": ref_exact[_content_key(by_name[n])]}
                for n in names
                if _content_key(by_name[n]) in ref_exact
            ),
            "near": [
                {"training": a, "reference": b, "distance": d}
                for d, a, b in pairs
                if d <= threshold
            ],
            "closest": [
                {"training": a, "reference": b, "distance": d}
                for d, a, b in pairs[:CLOSEST_REPORTED]
            ],
        }
    return _reports(config, root, rows, internal, references)


def _reports(
    config: dict[str, Any],
    root: Path,
    rows: list[dict[str, Any]],
    internal: list[tuple[int, str, str]],
    references: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    classes, split_cfg = config["classes"], config["split"]
    near_cfg, threshold = (
        config["near_duplicates"],
        config["near_duplicates"]["max_hamming"],
    )
    part = {p: [r for r in rows if r["partition"] == p] for p in PARTITIONS}
    distribution = _distribution(rows, classes)
    partition_of = {r["file_name"]: r["partition"] for r in rows}
    near_internal = [(d, a, b) for d, a, b in internal if d <= threshold]
    content = {p: {(r["crc32"], r["size_bytes"]) for r in part[p]} for p in PARTITIONS}
    names = {p: {r["file_name"] for r in part[p]} for p in PARTITIONS}
    total_annotations = sum(r["n_annotations"] for r in rows)
    checks = {
        "annotations_conserved": sum(
            r["n_annotations"] for p in PARTITIONS for r in part[p]
        )
        == total_annotations,
        "no_image_in_both_partitions": not names["train"] & names["dev"],
        "no_identical_content_across_partitions": not content["train"] & content["dev"],
        "no_near_duplicate_across_partitions": all(
            partition_of[a] == partition_of[b] for _, a, b in near_internal
        ),
        "min_images_per_class_reached": all(
            d["images_with_class"] >= split_cfg["min_images_per_class"]
            for d in distribution
        ),
        "no_exact_duplicate_with_evaluation_sets": not any(
            found["exact"] for found in references.values()
        ),
    }
    ordered = sorted(rows, key=lambda r: r["file_name"])
    yolo_dir = root / config["training"]["yolo_dir"]
    images_digest = _sha256_lines(
        [f"{r['file_name']}:{r['crc32']}:{r['size_bytes']}" for r in ordered]
    )
    label_hashes = {
        r["label_file"]: _sha256_bytes((yolo_dir / r["label_file"]).read_bytes())
        for r in ordered
    }
    labels_digest = _sha256_lines([f"{n}:{h}" for n, h in label_hashes.items()])
    fingerprint = {
        "dataset_version": "dentex-train-qed-"
        + _sha256_lines([images_digest, labels_digest])[:12],
        "images_sha256": images_digest,
        "labels_sha256": labels_digest,
        "annotations_json_sha256": _sha256_bytes(
            (root / config["training"]["annotations"]).read_bytes()
        ),
        "conversion_manifest_sha256": _sha256_bytes(
            (yolo_dir / "manifest.csv").read_bytes()
        ),
        "split_sha256": _sha256_lines(
            [f"{r['file_name']},{r['partition']}" for r in ordered]
        ),
        "config_sha256": _sha256_bytes(
            json.dumps(config, sort_keys=True).encode("utf-8")
        ),
        "seed": split_cfg["seed"],
        "python": platform.python_version(),
        "method": "images: sha256 over (file name, CRC32, size) of the retained "
        "archive members; labels: sha256 over every YOLO label file",
    }
    fractions = {
        "train": 1 - split_cfg["dev_fraction"],
        "dev": split_cfg["dev_fraction"],
    }
    split_report = {
        "unit": "radiograph",
        "method": "iterative multilabel stratification on class presence; "
        "duplicate groups assigned together",
        "seed": split_cfg["seed"],
        "dev_fraction": split_cfg["dev_fraction"],
        "images": {p: len(part[p]) for p in PARTITIONS},
        "target_images": {p: round(fractions[p] * len(rows)) for p in PARTITIONS},
        "annotations": {
            p: sum(r["n_annotations"] for r in part[p]) for p in PARTITIONS
        },
        "total_images": len(rows),
        "total_annotations": total_annotations,
        "groups": len({r["group_id"] for r in rows}),
        "multi_image_groups": sorted(
            g for g, n in Counter(r["group_id"] for r in rows).items() if n > 1
        ),
        "class_distribution": distribution,
        "checks": checks,
        "fingerprint": {k: fingerprint[k] for k in ("dataset_version", "split_sha256")},
        "limitations": LIMITATIONS,
    }
    leakage = {
        "near_duplicates": {
            "method": near_cfg["method"],
            "hash_bits": near_cfg["hash_size"] ** 2,
            "max_hamming": threshold,
            "action": "grouped inside the training data, reported for review against "
            "evaluation sets; never deleted",
        },
        "within_training": {
            "near": [
                {
                    "a": a,
                    "b": b,
                    "distance": d,
                    "same_partition": partition_of[a] == partition_of[b],
                }
                for d, a, b in near_internal
            ],
            "closest": [
                {"a": a, "b": b, "distance": d}
                for d, a, b in internal[:CLOSEST_REPORTED]
            ],
        },
        "against_evaluation_sets": references,
        "checks": checks,
    }
    return {
        "rows": rows,
        "split_report": split_report,
        "leakage_report": leakage,
        "fingerprint": fingerprint,
        "distribution": distribution,
    }


def _markdown(report: dict[str, Any], leakage: dict[str, Any]) -> str:
    images, targets = report["images"], report["target_images"]
    near = leakage["near_duplicates"]
    lines = [
        "# DentVision AI — training / development split",
        "",
        f"- Unit: {report['unit']}; method: {report['method']}; seed {report['seed']}",
        f"- Radiographs: train {images['train']} (target {targets['train']}), "
        f"dev {images['dev']} (target {targets['dev']}); "
        f"total {report['total_images']}",
        f"- Annotations: train {report['annotations']['train']}, "
        f"dev {report['annotations']['dev']}; total {report['total_annotations']}",
        f"- Duplicate groups with more than one radiograph: "
        f"{len(report['multi_image_groups'])}",
        f"- Dataset version: `{report['fingerprint']['dataset_version']}`",
        "",
        "| Partition | Class | Radiographs with class | Annotations | Share |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {d['partition']} | {d['class']} | {d['images_with_class']} | "
        f"{d['annotations']} | {d['share_of_partition_annotations']:.1%} |"
        for d in report["class_distribution"]
    ]
    lines += ["", "## Checks", ""]
    lines += [
        f"- {k}: {'OK' if ok else 'FAILED'}" for k, ok in report["checks"].items()
    ]
    lines += [
        "",
        "## Duplicates and near-duplicates",
        "",
        f"- Method: {near['method']} ({near['hash_bits']} bits), "
        f"Hamming distance <= {near['max_hamming']}",
        "- Near pairs inside the training data: "
        f"{len(leakage['within_training']['near'])}",
        "- Closest training pairs: "
        + "; ".join(
            f"{p['a']} ~ {p['b']} (d={p['distance']})"
            for p in leakage["within_training"]["closest"]
        ),
    ]
    for split, found in leakage["against_evaluation_sets"].items():
        closest = "; ".join(
            f"{f['training']} ~ {PurePosixPath(f['reference']).name} "
            f"(d={f['distance']})"
            for f in found["closest"]
        )
        lines.append(
            f"- {split}: {len(found['exact'])} exact, {len(found['near'])} near; "
            f"closest: {closest}"
        )
    lines += ["", "## Limitations", ""] + [
        f"- {item}" for item in report["limitations"]
    ]
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(result: dict[str, Any], output_dir: Path) -> list[Path]:
    """Write manifests, reports, fingerprint and the class-distribution chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for partition in PARTITIONS:
        path = output_dir / f"{partition}_manifest.csv"
        _write_csv(path, [r for r in result["rows"] if r["partition"] == partition])
        paths.append(path)
    path = output_dir / "class_distribution.csv"
    _write_csv(path, result["distribution"])
    paths.append(path)
    for name, key in (
        ("split_report.json", "split_report"),
        ("leakage_report.json", "leakage_report"),
        ("dataset_fingerprint.json", "fingerprint"),
    ):
        path = output_dir / name
        text = json.dumps(result[key], indent=2, ensure_ascii=False) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    path = output_dir / "split_report.md"
    markdown = _markdown(result["split_report"], result["leakage_report"])
    path.write_text(markdown, encoding="utf-8", newline="\n")
    paths.append(path)
    counts = result["split_report"]["images"]
    path = output_dir / "class_distribution.png"
    plot_class_distribution(
        [
            {
                "split": d["partition"],
                "label": d["class"],
                "annotations": d["annotations"],
            }
            for d in result["distribution"]
        ],
        path,
        panels=[
            ("train", f"Training partition: {counts['train']} radiographs"),
            ("dev", f"Development partition: {counts['dev']} radiographs"),
        ],
        notes=(
            "Annotations per class; each panel has its own scale.",
            "Source: class_distribution.csv in the same folder.",
        ),
    )
    paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 1 when a split check fails."""
    parser = argparse.ArgumentParser(description="Split DENTEX training radiographs.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--workers", type=int, help="override near_duplicates.workers")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.workers is not None:
        config["near_duplicates"]["workers"] = args.workers
    result = split_dataset(config)
    paths = write_outputs(result, Path(config["split"]["output_dir"]))
    report = result["split_report"]
    print(
        f"train {report['images']['train']} / dev {report['images']['dev']} "
        f"radiographs; {report['total_annotations']} annotations; "
        f"dataset {report['fingerprint']['dataset_version']}"
    )
    for path in paths:
        print(f"written {path}")
    failed = [name for name, ok in report["checks"].items() if not ok]
    for name in failed:
        print(f"CHECK FAILED: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
