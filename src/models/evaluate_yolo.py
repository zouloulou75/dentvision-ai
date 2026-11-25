"""Evaluate a trained YOLO detector: metrics, confusion matrix, curves, latency.

Runs Ultralytics validation on the development partition or on the official
DENTEX validation benchmark (``--partition benchmark``); the official test set
is refused (taxonomy not reconciled). Targets from the config are objectives,
reported as met or not met, never as results.

Example::

    python -m src.models.evaluate_yolo \\
        --weights runs/dentvision/yolo11n-baseline/weights/best.pt --partition dev
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.models.tracking import MlflowTracker, NullTracker
from src.models.yolo_common import load_config, load_yolo_class, write_data_yaml

EVALUATION_PARTITIONS = ("dev", "benchmark")
PLOT_PATTERNS = ("*.png", "*.csv", "*.yaml")


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall (0 when both are 0)."""
    return (
        0.0
        if precision + recall == 0
        else 2 * precision * recall / (precision + recall)
    )


def summarize_metrics(results: Any, classes: list[str]) -> dict[str, Any]:
    """Extract overall and per-class metrics from an Ultralytics ``DetMetrics``.

    Classes absent from the evaluated partition are reported with None values
    instead of zeros.
    """
    box = results.box
    precision, recall = float(box.mp), float(box.mr)
    overall = {
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
    }
    index = getattr(box, "ap_class_index", None)
    if index is None:
        index = getattr(results, "ap_class_index", [])
    per_class: dict[str, dict[str, float | None]] = {
        c: {
            "precision": None,
            "recall": None,
            "f1": None,
            "AP50": None,
            "AP50-95": None,
        }
        for c in classes
    }
    for j, class_id in enumerate(index):
        p, r = float(box.p[j]), float(box.r[j])
        per_class[classes[int(class_id)]] = {
            "precision": p,
            "recall": r,
            "f1": f1_score(p, r),
            "AP50": float(box.ap50[j]),
            "AP50-95": float(box.ap[j]),
        }
    matrix = getattr(getattr(results, "confusion_matrix", None), "matrix", None)
    return {
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": None if matrix is None else np.asarray(matrix).tolist(),
        "speed_ms": dict(getattr(results, "speed", {}) or {}),
    }


def latency_stats(durations_ms: Sequence[float]) -> dict[str, float | int]:
    """Count, mean, median, p95 and max of per-image latencies (ms)."""
    if not durations_ms:
        return {"n": 0}
    values = np.asarray(durations_ms, dtype=float)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def measure_latency(
    predict: Callable[[Any], Any], inputs: Sequence[Any], warmup: int
) -> dict[str, float | int]:
    """Time ``predict`` on each input after ``warmup`` untimed calls."""
    for item in inputs[:warmup]:
        predict(item)
    durations = []
    for item in inputs:
        start = time.perf_counter()
        predict(item)
        durations.append((time.perf_counter() - start) * 1000)
    return latency_stats(durations)


def learning_curves(results_csv: Path) -> list[tuple[int, dict[str, float]]]:
    """Per-epoch losses and metrics from Ultralytics ``results.csv``."""
    if not Path(results_csv).is_file():
        return []
    curves = []
    with Path(results_csv).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row = {key.strip(): value.strip() for key, value in row.items() if key}
            values = {}
            for name, text in row.items():
                try:
                    values[name] = float(text)
                except ValueError:
                    continue
            epoch = int(values.pop("epoch", len(curves) + 1))
            curves.append((epoch, values))
    return curves


def compare_to_targets(
    overall: dict[str, float], targets: dict[str, float]
) -> dict[str, dict[str, Any]]:
    """Each academic objective with the measured value and whether it is met."""
    return {
        name: {
            "target": target,
            "value": overall.get(name),
            "met": overall.get(name) is not None and overall[name] >= target,
        }
        for name, target in targets.items()
    }


def evaluate(
    config: dict[str, Any],
    weights: Path,
    partition: str = "dev",
    root: Path = Path("."),
    yolo_class: Any = None,
    tracker: Any = None,
) -> dict[str, Any]:
    """Validate ``weights`` on ``partition`` and measure latency; returns the report."""
    if partition not in EVALUATION_PARTITIONS:
        raise ValueError(
            f"partition {partition!r} refused: use {EVALUATION_PARTITIONS}; "
            "the official "
            "test set is unused until its taxonomy is reconciled"
        )
    dataset_dir = root / config["dataset_dir"]
    images_dir = dataset_dir / "images" / partition
    if not images_dir.is_dir():
        raise FileNotFoundError(f"{images_dir} missing: materialise the dataset first")
    data_yaml = write_data_yaml(dataset_dir, config["classes"], val_partition=partition)
    model = (yolo_class or load_yolo_class())(str(weights))
    settings = config["evaluation"]
    results = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=config["train"]["imgsz"],
        plots=True,
        project=str((root / config["project"]).resolve()),
        name=f"{config['run_name']}-eval-{partition}",
        exist_ok=True,
    )
    summary = summarize_metrics(results, config["classes"])
    images = sorted(images_dir.glob("*.png"))[: settings["latency_images"]]
    latency = measure_latency(
        lambda image: model.predict(
            str(image), imgsz=config["train"]["imgsz"], verbose=False
        ),
        images,
        settings["latency_warmup"],
    )
    report = {
        "weights": str(weights),
        "partition": partition,
        **summary,
        "latency_ms": latency,
        "targets": compare_to_targets(summary["overall"], settings["targets"]),
        "note": "targets are academic objectives, not results; no clinical validation",
    }
    tracker = tracker or NullTracker()
    with tracker.run(
        f"{config['run_name']}-eval-{partition}",
        tags={"stage": "evaluation", "partition": partition},
    ):
        tracker.log_metrics(
            {f"{partition}/{k}": v for k, v in summary["overall"].items()}
        )
        tracker.log_metrics(
            {
                f"{partition}/{name}/{metric}": value
                for name, values in summary["per_class"].items()
                for metric, value in values.items()
            }
        )
        tracker.log_metrics(
            {f"{partition}/latency_ms_{k}": v for k, v in latency.items()}
        )
        tracker.log_dict(report, f"evaluation_{partition}.json")
        save_dir = getattr(results, "save_dir", None)
        if save_dir:
            for pattern in PLOT_PATTERNS:
                for path in sorted(Path(save_dir).glob(pattern)):
                    tracker.log_artifact(path, f"evaluation_{partition}")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: evaluate, write the JSON report, print the overall metrics."""
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO detector.")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/yolo_baseline.yaml")
    )
    parser.add_argument(
        "--experiments", type=Path, default=Path("configs/yolo_experiments.yaml")
    )
    parser.add_argument("--experiment")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--partition", choices=EVALUATION_PARTITIONS, default="dev")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.experiments, args.experiment)
    tracker = (
        NullTracker()
        if args.no_mlflow
        else MlflowTracker(config["experiment_name"], config["mlflow"]["tracking_uri"])
    )
    report = evaluate(config, args.weights, args.partition, tracker=tracker)
    output = args.output or Path(f"reports/evaluation_{args.partition}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"written {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
