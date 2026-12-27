"""Retrain the tabular model and decide whether the challenger may replace it.

The challenger is trained by ``src.models.compare_tabular`` on the current
feature table, then both models are scored on the same Dev rows. It is accepted
only if it is clearly better overall and not worse at finding any diagnosis. An
accepted challenger is saved next to the served model, never in its place:
putting it into service stays a human decision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.models.compare_tabular import TARGET, compare
from src.models.tabular_baseline import DENTEX_OPTIONS, evaluate, load_dataset

CHALLENGER = Path("models/tabular/challenger.joblib")
MIN_GAIN = 0.01  # macro-F1
MAX_RECALL_LOSS = 0.05  # for each diagnosis


def dev_scores(model_path: Path, csv_path: Path) -> dict[str, Any]:
    """Macro-F1 and recall by diagnosis of a saved model on the Dev partition.

    ``model_path`` must be trusted: loading a joblib file can execute code.
    """
    data = load_dataset(csv_path, TARGET, **DENTEX_OPTIONS)
    model = joblib.load(model_path)
    X, y = data.X.loc[data.test_idx, model["features"]], data.y.loc[data.test_idx]
    report = evaluate(model["pipeline"], X, y)
    return {
        "classifier": model["classifier"],
        "data_sha256": model["data_sha256"],
        "macro_f1": report["macro avg"]["f1-score"],
        "recall": {label: report[label]["recall"] for label in sorted(y.unique())},
    }


def train_challenger(
    csv_path: Path, challenger: Path, report: Path, tracker: Any = None
) -> dict[str, Any]:
    """Select a classifier on Train, save it and return its Dev scores."""
    report.parent.mkdir(parents=True, exist_ok=True)
    compare(csv_path, report, challenger, tracker)
    return dev_scores(challenger, csv_path)


def quality_gate(
    current: dict[str, Any] | None, challenger: dict[str, Any]
) -> dict[str, Any]:
    """Accept the challenger, or list every reason to refuse it."""
    if current is None:
        return {"accepted": True, "reasons": ["no model to replace"]}
    reasons = []
    gain = challenger["macro_f1"] - current["macro_f1"]
    if gain < MIN_GAIN:
        reasons.append(f"macro-F1 gain {gain:+.3f}, at least {MIN_GAIN:+.3f} needed")
    for label, before in current["recall"].items():
        after = challenger["recall"].get(label, 0.0)
        if before - after > MAX_RECALL_LOSS:
            reasons.append(f"recall of {label} falls from {before:.2f} to {after:.2f}")
    accepted = not reasons
    if challenger["data_sha256"] == current["data_sha256"]:
        reasons.append("same data as the current model: new annotations are needed")
    return {"accepted": accepted, "reasons": reasons}
