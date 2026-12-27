"""Tabular classifiers (logistic regression by default) for genuinely labelled data.

Use it only with real observations and a real target, never with generated
rows. Rows that share a radiograph (or a patient) are not independent: pass
``--group <column>`` so train and test never share a group.

``--dentex`` applies the project's rules (docs/12-TABULAR-DATASET-FEASIBILITY.md):

- only the image, region, geometry and tooth columns are features; ids and the
  partition are not, and ``roi_std_intensity`` is left out as redundant;
- the project's own Train / Dev partition is used, not a new random split;
- teeth with several diagnoses are excluded: same tooth, different targets;
- the fitted model is saved with everything the API needs to check a request.

Classes are weighted, and macro metrics are reported next to a majority-class
reference. The saved model is a candidate, not a clinically validated one.
``src.models.compare_tabular`` chooses between the classifiers.

Example::

    python -m src.models.tabular_baseline --dentex --mlflow
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.tabular_features import (
    CATEGORICAL,
    GEOMETRY_FEATURES,
    GLOBAL_FEATURES,
    ROI_FEATURES,
)
from src.models.tracking import MlflowTracker, NullTracker

TEST_SIZE = 0.2
SEED = 42
DEFAULT_MODEL = Path("models/tabular/model.joblib")
EXPERIMENT = "dentvision-tabular"
TRACKING_URI = "sqlite:///mlflow.db"  # MLFLOW_TRACKING_URI overrides it

# |r| >= 0.8 with both roi_entropy and roi_contrast: dropping it removes both pairs.
REDUNDANT = ("roi_std_intensity",)
DENTEX_CSV = Path("data/processed/tabular/annotation_features.csv")
DENTEX_OPTIONS: dict[str, Any] = {
    "group": "file_name",
    "partition": "partition",
    "features": tuple(
        name
        for name in GLOBAL_FEATURES + ROI_FEATURES + GEOMETRY_FEATURES + CATEGORICAL
        if name not in REDUNDANT
    ),
    "categorical": CATEGORICAL,
    "unique_key": ("file_name", "fdi_tooth"),
}


def make_classifier(name: str = "logistic-regression") -> ClassifierMixin:
    """Return an unfitted classifier; ``random-forest-leaf<n>`` sets the leaf size."""
    if name == "logistic-regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    kind, _, leaf = name.partition("-leaf")
    if kind == "random-forest" and leaf.isdigit() and int(leaf) > 0:
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=int(leaf),
            class_weight="balanced",
            random_state=SEED,
        )
    raise ValueError(f"Unknown classifier '{name}'")


@dataclass
class Dataset:
    """Validated inputs with their train / test indexes."""

    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series | None
    train_idx: pd.Index
    test_idx: pd.Index
    rows_read: int


def split_rows(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series | None = None
) -> tuple[pd.Index, pd.Index]:
    """Return (train index, test index).

    Grouped (no group on both sides) when ``groups`` is given, otherwise a
    stratified row split, which is only valid for independent rows.
    """
    if groups is None:
        train_idx, test_idx = train_test_split(
            X.index, test_size=TEST_SIZE, random_state=SEED, stratify=y
        )
        return train_idx, test_idx
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_pos, test_pos = next(splitter.split(X, y, groups))
    return X.index[train_pos], X.index[test_pos]


def partition_rows(
    partition: pd.Series, groups: pd.Series | None = None
) -> tuple[pd.Index, pd.Index]:
    """Return the (train, dev) indexes of an existing partition column."""
    if set(partition.unique()) != {"train", "dev"}:
        raise ValueError("Partition column must contain exactly 'train' and 'dev'")
    train_idx = partition.index[partition == "train"]
    dev_idx = partition.index[partition == "dev"]
    if groups is not None and set(groups[train_idx]) & set(groups[dev_idx]):
        raise ValueError("A group appears in both train and dev")
    return train_idx, dev_idx


def build_pipeline(
    X: pd.DataFrame, classifier: str = "logistic-regression"
) -> Pipeline:
    """Impute + scale numeric columns, impute + one-hot categorical columns."""
    nums = X.select_dtypes(include="number").columns.tolist()
    cats = X.columns.difference(nums).tolist()
    if not nums and not cats:
        raise ValueError("No input features")
    transforms = []
    if nums:
        numeric = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        transforms.append(("numeric", numeric, nums))
    if cats:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transforms.append(("categorical", categorical, cats))
    return Pipeline(
        [
            ("prep", ColumnTransformer(transforms)),
            ("classifier", make_classifier(classifier)),
        ]
    )


def evaluate(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Per-class report plus the macro metrics suited to imbalanced classes."""
    predicted = pipe.predict(X)
    report = classification_report(y, predicted, output_dict=True, zero_division=0)
    report["balanced_accuracy"] = float(balanced_accuracy_score(y, predicted))
    report["roc_auc_ovr_macro"] = None  # undefined when a class is absent
    if set(y) == set(pipe.classes_):
        scores = pipe.predict_proba(X)
        if len(pipe.classes_) == 2:
            auc = roc_auc_score(y, scores[:, 1])
        else:
            auc = roc_auc_score(y, scores, multi_class="ovr", labels=pipe.classes_)
        report["roc_auc_ovr_macro"] = float(auc)
    return report


def majority_reference(y_train: pd.Series, y_test: pd.Series) -> dict[str, Any]:
    """Scores of always answering the most frequent training class."""
    label = y_train.mode()[0]
    constant = [label] * len(y_test)
    return {
        "class": str(label),
        "accuracy": float((y_test == label).mean()),
        "macro_f1": float(f1_score(y_test, constant, average="macro", zero_division=0)),
    }


def save_model(
    pipe: Pipeline, X: pd.DataFrame, path: Path, metadata: dict[str, Any]
) -> None:
    """Save the pipeline with the input schema the API validates against."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    bundle = {
        "pipeline": pipe,
        "features": X.columns.tolist(),
        "numeric": numeric,
        "categories": {
            name: sorted(X[name].dropna().unique().tolist())
            for name in X.columns
            if name not in numeric
        },
        "status": "candidate",
        "sklearn_version": sklearn.__version__,
        **metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def _check_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [name for name in columns if name not in df]
    if missing:
        raise ValueError(f"Columns not found: {missing}")


def load_dataset(
    csv_path: Path,
    target: str,
    group: str | None = None,
    *,
    partition: str | None = None,
    features: tuple[str, ...] | None = None,
    categorical: tuple[str, ...] = (),
    unique_key: tuple[str, ...] = (),
) -> Dataset:
    """Read, check and split a labelled CSV.

    ``group`` names a column (e.g. the radiograph file name) used only to keep
    related rows on the same side of the split; it is not used as a feature.
    ``partition`` names an existing train / dev column used instead of a new
    split. ``features`` restricts the inputs, ``categorical`` lists the ones to
    encode even if they look numeric. Rows sharing the same ``unique_key`` are
    all excluded.
    """
    df = pd.read_csv(csv_path)
    if target not in df:
        raise ValueError(f"Target column '{target}' not found")
    if df[target].isna().any():
        raise ValueError("Target contains missing values")
    needed = (*(features or ()), *categorical, *unique_key)
    _check_columns(df, needed if partition is None else (*needed, partition))
    rows_read = len(df)
    if unique_key:
        df = df[~df.duplicated(list(unique_key), keep=False)]
    if df[target].nunique() < 2:
        raise ValueError("At least two classes are required")
    groups = None
    if group is not None:
        if group not in df:
            raise ValueError(f"Group column '{group}' not found")
        if df[group].isna().any() or df[group].nunique() < 2:
            raise ValueError(
                "Group column needs at least two groups and no missing values"
            )
        groups = df[group]
    if features is None:
        X = df.drop(columns=[c for c in (target, group, partition) if c is not None])
    else:
        X = df[list(features)]
    if X.shape[1] == 0:
        raise ValueError("No input features")
    X = X.astype({name: str for name in categorical})
    y = df[target]
    if partition is not None:
        train_idx, test_idx = partition_rows(df[partition], groups)
    else:
        train_idx, test_idx = split_rows(X, y, groups)
    return Dataset(X, y, groups, train_idx, test_idx, rows_read)


def train(
    csv_path: Path,
    target: str,
    output: Path,
    group: str | None = None,
    *,
    classifier: str = "logistic-regression",
    model_output: Path | None = None,
    tracker: Any = None,
    extra_metrics: dict[str, float] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Fit ``classifier`` on ``csv_path`` and write the test classification report.

    ``options`` go to ``load_dataset``. ``model_output`` saves the fitted model
    and its input schema; ``extra_metrics`` are only recorded with the run.
    """
    data = load_dataset(csv_path, target, group, **options)
    X, y, train_idx, test_idx = data.X, data.y, data.train_idx, data.test_idx
    pipe = build_pipeline(X, classifier)
    pipe.fit(X.loc[train_idx], y.loc[train_idx])
    report = evaluate(pipe, X.loc[test_idx], y.loc[test_idx])
    report["majority_reference"] = majority_reference(y[train_idx], y[test_idx])
    report["rows"] = {
        "read": data.rows_read,
        "excluded": data.rows_read - len(X),
        "train": len(train_idx),
        "test": len(test_idx),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf8")

    metrics = {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "balanced_accuracy": report["balanced_accuracy"],
        "roc_auc_ovr_macro": report["roc_auc_ovr_macro"],
    }
    data_sha256 = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    tracker = tracker or NullTracker()
    with tracker.run(classifier, {"status": "candidate"}) as run_id:
        tracker.log_params(
            {
                "model": classifier,
                **pipe.named_steps["classifier"].get_params(),
                "seed": SEED,
                "features": ",".join(X.columns),
                "data_sha256": data_sha256,
                "rows": report["rows"],
            }
        )
        tracker.log_metrics({**metrics, **(extra_metrics or {})})
        tracker.log_artifact(output)
        if model_output is not None:
            metadata = {
                "classifier": classifier,
                "target": target,
                "metrics": metrics,
                "data_sha256": data_sha256,
                "mlflow_run_id": run_id,
            }
            save_model(pipe, X.loc[train_idx], model_output, metadata)
            tracker.log_artifact(model_output, "model")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: train, write and print the classification report."""
    parser = argparse.ArgumentParser(
        description="Tabular logistic-regression baseline."
    )
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--group", help="column whose rows must stay on one side")
    parser.add_argument(
        "--dentex", action="store_true", help="apply the project's DENTEX rules"
    )
    parser.add_argument("--output", type=Path, default=Path("reports/baseline.json"))
    parser.add_argument(
        "--model-output", type=Path, help=f"default with --dentex: {DEFAULT_MODEL}"
    )
    parser.add_argument("--mlflow", action="store_true", help="record an MLflow run")
    args = parser.parse_args(argv)
    options: dict[str, Any] = {"group": args.group}
    if args.dentex:
        if args.group or args.target:
            parser.error("--dentex already sets --target and --group")
        options = dict(DENTEX_OPTIONS)
        args.csv = args.csv or DENTEX_CSV
        args.target = "diagnosis"
        args.model_output = args.model_output or DEFAULT_MODEL
    elif args.csv is None or args.target is None:
        parser.error("--csv and --target are required without --dentex")
    report = train(
        args.csv,
        args.target,
        args.output,
        model_output=args.model_output,
        tracker=MlflowTracker(EXPERIMENT, TRACKING_URI) if args.mlflow else None,
        **options,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
