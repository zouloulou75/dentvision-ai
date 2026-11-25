"""Logistic-regression baseline for a genuinely labelled tabular dataset.

Use it only with real observations and a real target, never with generated
rows. Rows that share a radiograph (or a patient) are not independent: pass
``--group <column>`` so train and test never share a group. The features that
DENTEX really provides are listed in ``docs/01-VALIDATION-DATASET.md``.

Example::

    python -m src.models.tabular_baseline --csv data/processed/features.csv \\
        --target label --group file_name
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEST_SIZE = 0.2
SEED = 42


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


def build_pipeline(X: pd.DataFrame) -> Pipeline:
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
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def train(
    csv_path: Path, target: str, output: Path, group: str | None = None
) -> dict[str, Any]:
    """Fit the baseline on ``csv_path`` and write the test classification report.

    ``group`` names a column (e.g. the radiograph file name) used only to keep
    related rows on the same side of the split; it is not used as a feature.
    """
    df = pd.read_csv(csv_path)
    if target not in df:
        raise ValueError(f"Target column '{target}' not found")
    if df[target].isna().any():
        raise ValueError("Target contains missing values")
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
    X = df.drop(columns=[c for c in (target, group) if c is not None])
    y = df[target]
    pipe = build_pipeline(X)
    train_idx, test_idx = split_rows(X, y, groups)
    pipe.fit(X.loc[train_idx], y.loc[train_idx])
    report = classification_report(
        y.loc[test_idx],
        pipe.predict(X.loc[test_idx]),
        output_dict=True,
        zero_division=0,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: train, write and print the classification report."""
    parser = argparse.ArgumentParser(
        description="Tabular logistic-regression baseline."
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--group", help="column whose rows must stay on one side")
    parser.add_argument("--output", type=Path, default=Path("reports/baseline.json"))
    args = parser.parse_args(argv)
    print(json.dumps(train(args.csv, args.target, args.output, args.group), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
