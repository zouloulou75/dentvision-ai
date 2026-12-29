"""Compare two YOLO experiments repeated with several seeds, from their MLflow runs.

Two identical trainings already differ by about 0.02 mAP50, so one run of each
proves nothing. The challenger is worth keeping only when, on Dev, its mean mAP50
gains at least ``MIN_GAIN`` and its mean AP50 on periapical lesions does not drop.
The rule was written before any result was known. Nothing is promoted here.

Example::

    python -m src.models.compare_yolo yolo11s-1024 yolo11s-1024-teeth-init
"""

from __future__ import annotations

import argparse
import importlib
import os
from statistics import mean, stdev
from typing import Any

EXPERIMENT = "DentVision-AI-YOLO-Baseline"
SEEDS = (1, 2, 3)
MIN_GAIN = 0.02
RARE = "Periapical Lesion/AP50"
METRICS = (
    "mAP50",
    "mAP50-95",
    "precision",
    "recall",
    "Impacted/AP50",
    "Caries/AP50",
    "Deep Caries/AP50",
    RARE,
)


def finished_runs(client: Any, experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Metrics of the latest finished full training of each run name."""
    found = client.get_experiment_by_name(experiment)
    if found is None:
        return {}
    runs: dict[str, Any] = {}
    token = None
    while True:
        page = client.search_runs(
            [found.experiment_id],
            "attributes.status = 'FINISHED' and tags.mode = 'full'",
            order_by=["attributes.start_time DESC"],
            page_token=token,
        )
        for run in page:
            if "mAP50" in run.data.metrics:
                runs.setdefault(run.info.run_name, run.data.metrics)
        token = page.token
        if not token:
            return runs


def seeds_of(runs: dict[str, Any], name: str, seeds: tuple[int, ...]) -> dict[int, Any]:
    """Metrics of an experiment for each seed that is finished."""
    names = {seed: f"{name}-seed{seed}" for seed in seeds}
    return {seed: runs[n] for seed, n in names.items() if n in runs}


def decide(base: dict[int, Any], challenger: dict[int, Any]) -> tuple[bool | None, str]:
    """True to keep the challenger, False to reject it, None when runs are missing."""
    if len(base) < 2 or base.keys() != challenger.keys():
        return None, "entraînements manquants : pas de décision"
    gain, rare = (
        mean(r[m] for r in challenger.values()) - mean(r[m] for r in base.values())
        for m in ("mAP50", RARE)
    )
    text = f"mAP50 {gain:+.3f} (minimum +{MIN_GAIN}), lésions périapicales {rare:+.3f}"
    return gain >= MIN_GAIN and rare >= 0, text


def report(base_name: str, name: str, runs: dict[str, Any], seeds: tuple[int, ...]):
    """Markdown table of the means, then the decision."""
    base, challenger = (seeds_of(runs, n, seeds) for n in (base_name, name))

    def cell(group: dict[int, Any], metric: str) -> str:
        values = [r[metric] for r in group.values() if metric in r]
        if not values:
            return "-"
        spread = f" ± {stdev(values):.3f}" if len(values) > 1 else ""
        return f"{mean(values):.3f}{spread}"

    lines = [
        f"| Dev | {base_name} ({len(base)} runs) | {name} ({len(challenger)} runs) |",
        "|---|---|---|",
        *(f"| {m} | {cell(base, m)} | {cell(challenger, m)} |" for m in METRICS),
    ]
    keep, reason = decide(base, challenger)
    verdict = {True: "À garder", False: "À rejeter", None: "En attente"}[keep]
    return "\n".join([*lines, "", f"**{verdict}** : {reason}"])


def main(argv: list[str] | None = None) -> int:
    """CLI: print the comparison."""
    parser = argparse.ArgumentParser(description="Compare two YOLO experiments.")
    parser.add_argument("base")
    parser.add_argument("challenger")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args(argv)
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
    )
    runs = finished_runs(mlflow.MlflowClient())
    print(report(args.base, args.challenger, runs, tuple(args.seeds)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
