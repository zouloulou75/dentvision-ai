"""Feasibility analysis of a tabular dataset derived from DENTEX training radiographs.

One row per annotation (one diagnosis on one tooth), with:

- image-level statistics (size, mean / std intensity, entropy, contrast,
  sharpness): identical for every annotation of a radiograph;
- the same statistics on the annotated region (ROI = ground-truth box);
- box geometry, quadrant and tooth number (from the annotation);
- target ``diagnosis``, group ``file_name``, ``partition`` from the split.

This is evidence for docs/12-TABULAR-DATASET-FEASIBILITY.md, not a dataset
declared compliant, and no model is trained. Images are decoded in memory.

Example::

    python -m src.data.tabular_features --config configs/dataset.yaml
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.data.zip_images import map_zip_images

STATS = ("mean_intensity", "std_intensity", "entropy", "contrast", "sharpness")
GLOBAL_FEATURES = ("image_width", "image_height") + tuple(f"img_{s}" for s in STATS)
ROI_FEATURES = tuple(f"roi_{s}" for s in STATS)
GEOMETRY_FEATURES = ("box_width_rel", "box_height_rel", "box_cx_rel", "box_cy_rel")
CATEGORICAL = ("quadrant", "tooth_number")


def intensity_features(gray: np.ndarray) -> dict[str, float]:
    """Mean, std, Shannon entropy (bits), percentile contrast, Laplacian variance."""
    values = gray.astype(np.float32)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = histogram[histogram > 0] / histogram.sum()
    low, high = np.percentile(values, [5, 95])
    sharpness = math.nan
    if min(values.shape) >= 3:
        laplacian = (
            values[:-2, 1:-1]
            + values[2:, 1:-1]
            + values[1:-1, :-2]
            + values[1:-1, 2:]
            - 4 * values[1:-1, 1:-1]
        )
        sharpness = float(laplacian.var())
    return {
        "mean_intensity": float(values.mean()),
        "std_intensity": float(values.std()),
        "entropy": float(-(p * np.log2(p)).sum()),
        "contrast": float((high - low) / (high + low)) if high + low > 0 else 0.0,
        "sharpness": sharpness,
    }


def image_rows(
    boxes: dict[str, list[dict[str, Any]]], member: str, image: Image.Image
) -> list[dict[str, Any]]:
    """Feature rows for every annotation of one radiograph (picklable via partial)."""
    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    global_stats = {f"img_{k}": v for k, v in intensity_features(gray).items()}
    rows = []
    for box in boxes[member]:
        x, y, w, h = (int(round(v)) for v in box["bbox"])
        crop = gray[max(y, 0) : y + h, max(x, 0) : x + w]
        roi = intensity_features(crop) if crop.size else dict.fromkeys(STATS, math.nan)
        rows.append(
            {
                **{k: v for k, v in box.items() if k != "bbox"},
                "image_width": width,
                "image_height": height,
                **global_stats,
                **{f"roi_{k}": v for k, v in roi.items()},
                "box_width_rel": w / width,
                "box_height_rel": h / height,
                "box_cx_rel": (x + w / 2) / width,
                "box_cy_rel": (y + h / 2) / height,
            }
        )
    return rows


def build_rows(
    config: dict[str, Any], root: Path = Path("."), workers: int = 1
) -> pd.DataFrame:
    """One row per retained training annotation, with split partition and features."""
    training = config["training"]
    doc = json.loads((root / training["annotations"]).read_text(encoding="utf-8"))
    bbox_of = {a["id"]: a["bbox"] for a in doc["annotations"]}
    partition_of, member_of = {}, {}
    for partition in ("train", "dev"):
        path = root / config["split"]["output_dir"] / f"{partition}_manifest.csv"
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                partition_of[row["file_name"]] = partition
                member_of[row["file_name"]] = row["archive_member"]
    boxes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    manifest = root / training["yolo_dir"] / "manifest.csv"
    with manifest.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            tooth = int(row["fdi_tooth"])
            boxes[member_of[row["file_name"]]].append(
                {
                    "annotation_id": int(row["annotation_id"]),
                    "file_name": row["file_name"],
                    "partition": partition_of[row["file_name"]],
                    "diagnosis": row["class_name"],
                    "fdi_tooth": tooth,
                    "quadrant": str(tooth // 10),
                    "tooth_number": str(tooth % 10),
                    "bbox": bbox_of[int(row["annotation_id"])],
                }
            )
    func = functools.partial(image_rows, dict(boxes))
    results = map_zip_images(
        root / training["archive"], sorted(boxes), func, workers, with_member=True
    )
    rows = [row for member in sorted(results) for row in results[member]]
    return pd.DataFrame(rows).sort_values("annotation_id", ignore_index=True)


def analyse(frame: pd.DataFrame, min_rows: int = 2000) -> dict[str, Any]:
    """Counts, missing values, imbalance, correlations and variance structure."""
    numeric = list(GLOBAL_FEATURES + ROI_FEATURES + GEOMETRY_FEATURES)
    per_image = frame.groupby("file_name").size()
    teeth = frame.groupby(["file_name", "fdi_tooth"]).size()
    classes = frame["diagnosis"].value_counts()
    corr = frame[numeric].corr()
    strong = sorted(
        {
            tuple(sorted((a, b))) + (round(float(corr.loc[a, b]), 3),)
            for a in numeric
            for b in numeric
            if a != b and abs(corr.loc[a, b]) >= 0.8
        }
    )
    total_var = frame[numeric].var()
    between = frame.groupby("file_name")[numeric].mean().var()
    return {
        "rows": int(len(frame)),
        "radiographs": int(frame["file_name"].nunique()),
        "rows_per_radiograph": {
            "min": int(per_image.min()),
            "median": float(per_image.median()),
            "max": int(per_image.max()),
        },
        "teeth": int(len(teeth)),
        "teeth_with_several_diagnoses": int((teeth > 1).sum()),
        "rows_on_teeth_with_several_diagnoses": int(teeth[teeth > 1].sum()),
        "rows_by_partition": frame["partition"].value_counts().to_dict(),
        "radiographs_by_partition": frame.groupby("partition")["file_name"]
        .nunique()
        .to_dict(),
        "class_counts": classes.to_dict(),
        "imbalance_ratio": round(float(classes.max() / classes.min()), 2),
        "missing_values": {k: int(v) for k, v in frame.isna().sum().items() if v},
        "numeric_features": numeric,
        "categorical_features": list(CATEGORICAL),
        "strong_correlations": [{"a": a, "b": b, "pearson": r} for a, b, r in strong],
        "share_of_variance_between_radiographs": {
            k: round(float(between[k] / total_var[k]), 3) if total_var[k] > 0 else None
            for k in numeric
        },
        "guide_minimum_rows": min_rows,
        "rows_reach_minimum": bool(len(frame) >= min_rows),
        "independent_units_reach_minimum": bool(
            frame["file_name"].nunique() >= min_rows
        ),
        "diagnosis_by_quadrant": {
            q: dict(Counter(frame.loc[frame["quadrant"] == q, "diagnosis"]))
            for q in sorted(frame["quadrant"].unique())
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: build the feature table and write the analysis."""
    parser = argparse.ArgumentParser(description="Tabular feasibility analysis.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/tabular"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/tabular_feasibility.json")
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    frame = build_rows(config, workers=args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output / "annotation_features.csv", index=False, lineterminator="\n"
    )
    report = analyse(frame)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{report['rows']} rows from {report['radiographs']} radiographs; "
        f"written {args.output / 'annotation_features.csv'} and {args.report}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
