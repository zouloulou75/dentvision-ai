"""Tabular baseline tests on a synthetic, explicitly fake dataset.

The rows below are generated for testing the code path only; they are not
dental observations and must never be used as project data.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.models.tabular_baseline import main, split_rows, train


@pytest.fixture()
def synthetic_csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 160
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "kind": rng.choice(["a", "b"], size=n),
            "group_id": np.repeat([f"g{i}" for i in range(40)], 4),
        }
    )
    df["label"] = ((df["x1"] + (df["kind"] == "a")) > 0.5).astype(int)
    df.loc[3, "x2"] = np.nan  # imputation path
    path = tmp_path / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def test_stratified_baseline_learns_and_writes_report(synthetic_csv, tmp_path):
    output = tmp_path / "report.json"
    report = train(synthetic_csv, "label", output)
    assert report["accuracy"] > 0.7
    assert json.loads(output.read_text())["accuracy"] == report["accuracy"]


def test_grouped_split_never_shares_a_group(synthetic_csv):
    df = pd.read_csv(synthetic_csv)
    X, y = df.drop(columns=["label", "group_id"]), df["label"]
    train_idx, test_idx = split_rows(X, y, df["group_id"])
    assert set(df.loc[train_idx, "group_id"]).isdisjoint(df.loc[test_idx, "group_id"])
    assert len(train_idx) + len(test_idx) == len(df)


def test_grouped_training_runs(synthetic_csv, tmp_path):
    report = train(synthetic_csv, "label", tmp_path / "r.json", group="group_id")
    assert "accuracy" in report


@pytest.mark.parametrize(
    "frame,target,group,message",
    [
        (pd.DataFrame({"x": [1, 2], "y": [0, 1]}), "missing", None, "not found"),
        (pd.DataFrame({"x": [1, 2], "y": [0, None]}), "y", None, "missing values"),
        (pd.DataFrame({"x": [1, 2], "y": [1, 1]}), "y", None, "two classes"),
        (pd.DataFrame({"y": [0, 1, 0, 1]}), "y", None, "No input features"),
        (pd.DataFrame({"x": [1, 2], "y": [0, 1]}), "y", "g", "Group column 'g'"),
        (
            pd.DataFrame({"x": [1, 2], "y": [0, 1], "g": ["a", "a"]}),
            "y",
            "g",
            "two groups",
        ),
    ],
)
def test_invalid_inputs_are_rejected(tmp_path, frame, target, group, message):
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        train(path, target, tmp_path / "r.json", group)


def test_cli(synthetic_csv, tmp_path, capsys):
    output = tmp_path / "cli.json"
    args = ["--csv", str(synthetic_csv), "--target", "label", "--group", "group_id"]
    assert main(args + ["--output", str(output)]) == 0
    assert output.exists() and "accuracy" in capsys.readouterr().out
