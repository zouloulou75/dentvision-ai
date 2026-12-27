"""Data drift: do new radiographs look like the training radiographs?

Each variable of the new data is compared with the Train partition:

- numeric: Kolmogorov-Smirnov test, on one value per radiograph (the mean of its
  rows), because the rows of a radiograph are not independent;
- categorical: chi-squared test, on the annotations;
- both: PSI (population stability index), which measures the size of the change.

A variable drifts when its p-value, corrected for the number of variables
(Bonferroni), is under ``ALPHA`` and its PSI reaches ``PSI_LIMIT``. Drift is
declared when at least ``SHARE_LIMIT`` of the variables drift. It means that the
data changed, not that the model became worse: that needs new expert labels.

Examples::

    python -m src.monitoring.drift                       # Dev partition
    python -m src.monitoring.drift --images new_folder   # images, no annotation
    python -m src.monitoring.drift --images data/processed/yolo_dataset/images/dev \
        --simulate dark                                  # demonstration
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import stats

from src.data.tabular_features import CATEGORICAL, intensity_features
from src.models.tabular_baseline import DENTEX_CSV, DENTEX_OPTIONS
from src.monitoring.drift_report import render

ALPHA = 0.05
PSI_LIMIT = 0.2  # usual reading: < 0.1 stable, 0.1-0.2 moderate, >= 0.2 major
SHARE_LIMIT = 0.3
MIN_RADIOGRAPHS = 50  # with fewer, PSI is high by chance alone
BINS = 10
GROUP = "file_name"
CATEGORIES = CATEGORICAL + ("diagnosis",)
VARIABLES = DENTEX_OPTIONS["features"] + ("diagnosis",)
IMAGE_COLUMNS = [n for n in VARIABLES if n.startswith(("image_", "img_"))]
SUFFIXES = {".png", ".jpg", ".jpeg"}
SIMULATIONS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "dark": lambda image: image.point(lambda value: value * 0.6),
    "blur": lambda image: image.filter(ImageFilter.GaussianBlur(2)),
}


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index of two arrays of counts over the same bins."""
    # half a count per bin: an empty bin would give an infinite index
    p = (expected + 0.5) / (expected + 0.5).sum()
    q = (actual + 0.5) / (actual + 0.5).sum()
    return float(((q - p) * np.log(q / p)).sum())


def compare_numeric(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    """KS test, and PSI over the deciles of the reference."""
    a, b = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    test = stats.ks_2samp(a, b)
    edges = np.unique(np.quantile(a, np.linspace(0, 1, BINS + 1)[1:-1]))
    counts = [
        np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1)
        for values in (a, b)
    ]
    limits = [f"{edge:.4g}" for edge in edges]
    labels = [f"≤ {limits[0]}"]
    labels += [f"{low} à {high}" for low, high in zip(limits, limits[1:])]
    labels += [f"> {limits[-1]}"]
    return {
        "test": "KS",
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "psi": psi(*counts),
        "bins": labels,
        "reference": (counts[0] / len(a)).tolist(),
        "current": (counts[1] / len(b)).tolist(),
        "reference_mean": float(a.mean()),
        "current_mean": float(b.mean()),
    }


def compare_categorical(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    """Chi-squared test and PSI over every category seen on either side."""
    a, b = (s.dropna().astype(str).value_counts() for s in (reference, current))
    labels = sorted(set(a.index) | set(b.index))
    table = np.array([s.reindex(labels, fill_value=0) for s in (a, b)])
    test = stats.chi2_contingency(table)
    return {
        "test": "Chi²",
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "psi": psi(*table),
        "bins": labels,
        "reference": (table[0] / table[0].sum()).tolist(),
        "current": (table[1] / table[1].sum()).tolist(),
    }


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    """Compare every variable available in both tables (one row per annotation)."""
    counts = {
        "reference_radiographs": int(reference[GROUP].nunique()),
        "current_radiographs": int(current[GROUP].nunique()),
    }
    if min(counts.values()) < MIN_RADIOGRAPHS:
        raise ValueError(f"At least {MIN_RADIOGRAPHS} radiographs needed: {counts}")
    names = [
        name
        for name in VARIABLES
        if all(name in t and t[name].notna().any() for t in (reference, current))
    ]
    if not names:
        raise ValueError("No variable in common with the reference")
    numeric = [name for name in names if name not in CATEGORIES]
    means = [t.groupby(GROUP)[numeric].mean() for t in (reference, current)]
    results = []
    for name in names:
        if name in numeric:
            result = compare_numeric(means[0][name], means[1][name])
        else:
            result = compare_categorical(reference[name], current[name])
        corrected = min(1.0, result["p_value"] * len(names))
        drift = corrected < ALPHA and result["psi"] >= PSI_LIMIT
        results.append(
            {"variable": name, **result, "p_corrected": corrected, "drift": drift}
        )
    drifting = [r["variable"] for r in results if r["drift"]]
    share = len(drifting) / len(names)
    return {
        "drift_detected": share >= SHARE_LIMIT,
        "drifting_variables": drifting,
        "drifting_share": share,
        "not_compared": [name for name in VARIABLES if name not in names],
        **counts,
        "thresholds": {
            "alpha": ALPHA,
            "psi": PSI_LIMIT,
            "share_of_variables": SHARE_LIMIT,
        },
        "variables": results,
    }


def image_table(folder: Path, simulate: str | None = None) -> pd.DataFrame:
    """Image-level variables of every PNG or JPEG of a folder, read in memory."""
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)

    def row(path: Path) -> dict[str, Any]:
        with Image.open(path) as image:
            gray = image.convert("L")
        if simulate:
            gray = SIMULATIONS[simulate](gray)
        values = intensity_features(np.asarray(gray))
        return {
            GROUP: path.name,
            "image_width": gray.width,
            "image_height": gray.height,
            **{f"img_{name}": value for name, value in values.items()},
        }

    with ThreadPoolExecutor(4) as pool:
        return pd.DataFrame(list(pool.map(row, paths)), columns=[GROUP, *IMAGE_COLUMNS])


def main(argv: list[str] | None = None) -> int:
    """CLI: write the JSON decision and the HTML report."""
    parser = argparse.ArgumentParser(description="Data drift against Train.")
    parser.add_argument("--table", type=Path, default=DENTEX_CSV)
    parser.add_argument("--images", type=Path, help="folder of new radiographs")
    parser.add_argument("--simulate", choices=SIMULATIONS, help="alter --images")
    parser.add_argument("--output", type=Path, default=Path("reports/drift"))
    args = parser.parse_args(argv)
    if args.simulate and not args.images:
        parser.error("--simulate needs --images")
    table = pd.read_csv(args.table)
    reference = table[table["partition"] == "train"]
    if args.images:
        current, source = image_table(args.images, args.simulate), str(args.images)
        if args.simulate:
            source += f" (dérive simulée : {args.simulate})"
    else:
        current, source = table[table["partition"] == "dev"], "partition Dev"
    try:
        report = {"source": source, **detect_drift(reference, current)}
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, text in (
        ("drift.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n"),
        ("drift.html", render(report)),
    ):
        (args.output / name).write_text(text, encoding="utf-8", newline="\n")
    print(
        f"drift: {report['drift_detected']} - {len(report['drifting_variables'])} of "
        f"{len(report['variables'])} variables {report['drifting_variables']}; "
        f"written {args.output / 'drift.html'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
