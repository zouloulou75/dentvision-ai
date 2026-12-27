"""Compare tabular classifiers on DENTEX and save the best one.

The choice uses grouped, stratified cross-validation inside Train only (no
radiograph on both sides of a fold), by mean macro-F1. Every classifier is then
refitted on Train and scored on Dev, which never influences the choice. The
official validation split is not used.

Example::

    python -m src.models.compare_tabular --mlflow
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from src.models.tabular_baseline import (
    DEFAULT_MODEL,
    DENTEX_CSV,
    DENTEX_OPTIONS,
    EXPERIMENT,
    SEED,
    TRACKING_URI,
    Dataset,
    build_pipeline,
    load_dataset,
    train,
)
from src.models.tracking import MlflowTracker

TARGET = "diagnosis"
CANDIDATES = (
    "logistic-regression",
    "random-forest-leaf1",
    "random-forest-leaf5",
    "random-forest-leaf10",
    "random-forest-leaf20",
)
SCORING = {
    "macro_f1": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc_ovr_macro": "roc_auc_ovr",
}


def cross_validation(data: Dataset, name: str, folds: int = 5) -> dict[str, float]:
    """Mean and standard deviation of each metric over grouped folds of Train."""
    X, y = data.X.loc[data.train_idx], data.y.loc[data.train_idx]
    scores = cross_validate(
        build_pipeline(X, name),
        X,
        y,
        groups=data.groups.loc[data.train_idx],
        cv=StratifiedGroupKFold(folds, shuffle=True, random_state=SEED),
        scoring=SCORING,
        error_score="raise",
    )
    result = {}
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        result[f"cv_{metric}_mean"] = float(values.mean())
        result[f"cv_{metric}_std"] = float(values.std())
    return result


def compare(
    csv_path: Path, output: Path, model_output: Path, tracker: Any = None
) -> dict[str, Any]:
    """Choose on Train by cross-validation, report Dev, save the chosen model."""
    data = load_dataset(csv_path, TARGET, **DENTEX_OPTIONS)
    cv = {name: cross_validation(data, name) for name in CANDIDATES}
    best = max(CANDIDATES, key=lambda name: cv[name]["cv_macro_f1_mean"])
    results = {}
    for name in CANDIDATES:
        report = train(
            csv_path,
            TARGET,
            output.parent / f"tabular_{name}.json",
            classifier=name,
            model_output=model_output if name == best else None,
            tracker=tracker,
            extra_metrics=cv[name],
            **DENTEX_OPTIONS,
        )
        results[name] = {
            **cv[name],
            "dev_accuracy": report["accuracy"],
            "dev_macro_f1": report["macro avg"]["f1-score"],
            "dev_balanced_accuracy": report["balanced_accuracy"],
            "dev_roc_auc_ovr_macro": report["roc_auc_ovr_macro"],
            "dev_f1_by_class": {
                label: report[label]["f1-score"] for label in sorted(data.y.unique())
            },
        }
    summary = {"selected": best, "criterion": "cv_macro_f1_mean", "models": results}
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: compare, save the best model and print the summary."""
    parser = argparse.ArgumentParser(description="Compare tabular classifiers.")
    parser.add_argument("--csv", type=Path, default=DENTEX_CSV)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/tabular_comparison.json")
    )
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--mlflow", action="store_true", help="record one run each")
    args = parser.parse_args(argv)
    tracker = MlflowTracker(EXPERIMENT, TRACKING_URI) if args.mlflow else None
    summary = compare(args.csv, args.output, args.model_output, tracker)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
