"""Prefect flow: check drift, retrain if needed, keep the challenger if better.

Run once (see docs/09-IMPLEMENTATION.md for the scheduled deployment)::

    python -m flows.retraining --images data/processed/yolo_dataset/images/dev \
        --simulate dark

Outcomes: ``not_enough_data``, ``no_drift``, ``challenger_rejected`` or
``challenger_ready``. The served model is never replaced by this flow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from prefect import flow, get_run_logger, task

from src.models.compare_tabular import EXPERIMENT, TRACKING_URI
from src.models.retrain import CHALLENGER, dev_scores, quality_gate, train_challenger
from src.models.tabular_baseline import DEFAULT_MODEL, DENTEX_CSV
from src.models.tracking import MlflowTracker
from src.monitoring.drift import (
    MIN_RADIOGRAPHS,
    SUFFIXES,
    detect_drift,
    image_table,
)
from src.monitoring.drift_report import render

INCOMING = Path("data/incoming")
OUTPUT = Path("reports/retraining")


@task
def count_radiographs(images: Path) -> int:
    """Number of PNG or JPEG files; 0 when the folder does not exist."""
    if not images.is_dir():
        return 0
    return sum(path.suffix.lower() in SUFFIXES for path in images.iterdir())


@task(retries=2, retry_delay_seconds=10)
def check_drift(
    images: Path, table: Path, simulate: str | None, output: Path
) -> dict[str, Any]:
    """Compare the folder with Train and write the HTML report."""
    reference = pd.read_csv(table).query("partition == 'train'")
    source = f"{images} (dérive simulée : {simulate})" if simulate else str(images)
    result = detect_drift(reference, image_table(images, simulate))
    output.mkdir(parents=True, exist_ok=True)
    page = render({"source": source, **result})
    (output / "drift.html").write_text(page, encoding="utf-8", newline="\n")
    return result


@task(retries=1, retry_delay_seconds=10)
def retrain(table: Path, challenger: Path, output: Path, mlflow: bool) -> dict:
    """Train the challenger and score it on Dev."""
    tracker = MlflowTracker(EXPERIMENT, TRACKING_URI) if mlflow else None
    return train_challenger(table, challenger, output / "comparison.json", tracker)


@task
def score_current(model: Path, table: Path) -> dict[str, Any] | None:
    """Score the served model on the same Dev rows; None without a model."""
    return dev_scores(model, table) if model.is_file() else None


@flow(name="dentvision-retraining", log_prints=True)
def retraining_flow(
    images: Path = INCOMING,
    simulate: str | None = None,
    table: Path = DENTEX_CSV,
    model: Path = DEFAULT_MODEL,
    challenger: Path = CHALLENGER,
    output: Path = OUTPUT,
    mlflow: bool = True,
) -> dict[str, Any]:
    """Drift check -> retraining -> quality gate; returns and saves the decision."""
    logger = get_run_logger()
    decision: dict[str, Any] = {"images": str(images), "simulated": simulate}
    found = count_radiographs(images)
    if found < MIN_RADIOGRAPHS:
        decision |= {"outcome": "not_enough_data", "radiographs": found}
    else:
        drift = check_drift(images, table, simulate, output)
        decision["drifting_variables"] = drift["drifting_variables"]
        if not drift["drift_detected"]:
            decision["outcome"] = "no_drift"
        else:
            current = score_current(model, table)
            # written under a temporary name: a refused model never stays there
            trial = challenger.with_suffix(".trial")
            try:
                new = retrain(table, trial, output, mlflow)
                gate = quality_gate(current, new)
                if gate["accepted"]:
                    trial.replace(challenger)
            finally:
                trial.unlink(missing_ok=True)
            outcome = "challenger_ready" if gate["accepted"] else "challenger_rejected"
            decision |= {"outcome": outcome, "current": current, "challenger": new}
            decision["reasons"] = gate["reasons"]
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(decision, indent=2, ensure_ascii=False) + "\n"
    (output / "decision.json").write_text(text, encoding="utf-8", newline="\n")
    logger.info("%s %s", decision["outcome"], decision.get("reasons", ""))
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the retraining flow once.")
    parser.add_argument("--images", type=Path, default=INCOMING)
    parser.add_argument("--simulate", choices=["dark", "blur"])
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    retraining_flow(args.images, args.simulate, mlflow=not args.no_mlflow)
