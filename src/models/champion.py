"""Register the served tabular model and make it champion, with a human approval.

``check`` scores the model on Dev against ``configs/tabular_champion.yaml`` and
writes nothing. ``promote`` does the same check, then records the model in MLflow,
registers it and gives it the ``champion`` alias. A model that misses a target is
refused before anything is registered. Champion means approved by the team for
this project: it is neither a clinical validation nor a deployment.

Example::

    python -m src.models.champion check
    python -m src.models.champion promote --approved-by "First Last"
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.models.compare_tabular import EXPERIMENT, TRACKING_URI
from src.models.retrain import dev_scores
from src.models.tabular_baseline import DEFAULT_MODEL, DENTEX_CSV
from src.models.tracking import MlflowTracker, promote, register_candidate

CONFIG = Path("configs/tabular_champion.yaml")


def check(model: Path, csv_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Dev metrics of the model and the targets it misses."""
    scores = dev_scores(model, csv_path)
    metrics = {"macro_f1": scores["macro_f1"]}
    metrics |= {f"recall {name}": value for name, value in scores["recall"].items()}
    targets = config["targets"]
    unknown = [name for name in targets if name not in metrics]
    if unknown:
        raise ValueError(f"unknown targets: {unknown}")
    return {
        "classifier": scores["classifier"],
        # same id as the one shown by /health for the served model
        "model_id": hashlib.sha256(model.read_bytes()).hexdigest()[:12],
        "metrics": metrics,
        "targets": targets,
        "missed": [name for name in targets if metrics[name] < targets[name]],
    }


def promote_model(
    model: Path, report: dict[str, Any], name: str, approved_by: str, tracker: Any
) -> str:
    """Record, register and promote a checked model; returns its version."""
    if not approved_by.strip():
        raise PermissionError("promotion requires a named human approver")
    if report["missed"]:
        raise ValueError(f"targets not met, promotion refused: {report['missed']}")
    client = tracker.mlflow.MlflowClient()
    run_name = f"champion-{report['classifier']}"
    with tracker.run(run_name, {"model_id": report["model_id"]}) as run_id:
        tracker.log_metrics(report["metrics"])
        tracker.log_dict(report, "champion_check.json")
        if not tracker.log_artifact(model, "model"):
            raise FileNotFoundError(model)
    version = register_candidate(client, name, run_id, "model")
    promote(client, name, version, report["metrics"], report["targets"], approved_by)
    client.set_model_version_tag(name, version, "status", "champion")
    client.set_model_version_tag(name, version, "model_id", report["model_id"])
    return version


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exit code 1 when the model may not become champion."""
    parser = argparse.ArgumentParser(description="Champion of the tabular models.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--csv", type=Path, default=DENTEX_CSV)
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("promote").add_argument("--approved-by", required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = check(args.model, args.csv, config)
    print(json.dumps(report, indent=2))
    if report["missed"]:
        print(f"REFUSED: targets not met: {', '.join(report['missed'])}")
        return 1
    print("All targets are met.")
    if args.command == "promote":
        name = config["registered_model"]
        tracker = MlflowTracker(EXPERIMENT, TRACKING_URI)
        version = promote_model(args.model, report, name, args.approved_by, tracker)
        print(f"{name} version {version} is champion, approved by {args.approved_by}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
