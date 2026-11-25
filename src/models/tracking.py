"""MLflow tracking and Model Registry helpers; MLflow is imported only when used.

Promotion is never automatic. A registered version gets the ``candidate``
alias; ``champion`` needs a named human approver and metrics that meet the
targets. No code sets a production stage or deploys anything.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested dict to dotted keys: {"train": {"epochs": 50}} -> {"train.epochs": 50}."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def metric_name(name: str) -> str:
    """MLflow-safe metric name: ``metrics/mAP50(B)`` -> ``metrics/mAP50_B``."""
    return re.sub(r"[^0-9A-Za-z_\-./ ]", "_", name).strip("_ ")


class MlflowTracker:
    """Thin wrapper so the training code never talks to MLflow directly."""

    def __init__(
        self,
        experiment: str,
        tracking_uri: str | None = None,
        mlflow_module: Any = None,
    ) -> None:
        self.mlflow = mlflow_module or importlib.import_module("mlflow")
        uri = os.environ.get("MLFLOW_TRACKING_URI") or tracking_uri
        if uri:
            self.mlflow.set_tracking_uri(uri)
        self.mlflow.set_experiment(experiment)

    @contextlib.contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None) -> Iterator[str]:
        """Open a run and yield its id."""
        with self.mlflow.start_run(run_name=name, tags=tags) as active:
            yield active.info.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        """Log nested parameters; MLflow limits values, so they are truncated."""
        self.mlflow.log_params({k: str(v)[:500] for k, v in flatten(params).items()})

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log numeric metrics; None values are skipped, names made MLflow-safe."""
        values = {metric_name(k): float(v) for k, v in metrics.items() if v is not None}
        if values:
            self.mlflow.log_metrics(values, step=step)

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> bool:
        """Log a file if it exists; returns whether it was logged."""
        if not Path(path).is_file():
            return False
        self.mlflow.log_artifact(str(path), artifact_path)
        return True

    def log_dict(self, data: dict[str, Any], file_name: str) -> None:
        """Store a dict as a JSON or YAML artifact (chosen from the extension)."""
        self.mlflow.log_dict(data, file_name)


class NullTracker:
    """Same interface, records nothing: used with --no-mlflow."""

    @contextlib.contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None) -> Iterator[str]:
        yield "mlflow-disabled"

    def log_params(self, params: dict[str, Any]) -> None:
        """Ignore parameters."""

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Ignore metrics."""

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> bool:
        """Ignore artifacts."""
        return False

    def log_dict(self, data: dict[str, Any], file_name: str) -> None:
        """Ignore dicts."""


def register_candidate(
    client: Any, model_name: str, run_id: str, artifact_path: str = "weights"
) -> str:
    """Register a run's weights as a new version with the ``candidate`` alias.

    ``client`` is an ``mlflow.MlflowClient``. The version is tagged as awaiting
    human review; nothing is promoted.
    """
    try:
        client.get_registered_model(model_name)
    except Exception:  # MLflow raises RestException when the model is unknown
        client.create_registered_model(model_name)
    version = client.create_model_version(
        name=model_name, source=f"runs:/{run_id}/{artifact_path}", run_id=run_id
    )
    client.set_registered_model_alias(model_name, "candidate", version.version)
    client.set_model_version_tag(
        model_name, version.version, "status", "awaiting human review"
    )
    return str(version.version)


def promote(
    client: Any,
    model_name: str,
    version: str,
    metrics: dict[str, float],
    targets: dict[str, float],
    approved_by: str,
) -> None:
    """Give ``version`` the ``champion`` alias after explicit human approval.

    Refuses without a named approver or when any target is not met. Serving
    the champion remains a separate, manual deployment decision.
    """
    if not approved_by or not approved_by.strip():
        raise PermissionError("promotion requires a named human approver")
    unmet = {
        name: {"value": metrics.get(name), "target": target}
        for name, target in targets.items()
        if metrics.get(name) is None or metrics[name] < target
    }
    if unmet:
        raise ValueError(f"targets not met, promotion refused: {unmet}")
    client.set_registered_model_alias(model_name, "champion", version)
    client.set_model_version_tag(
        model_name, version, "approved_by", approved_by.strip()
    )
