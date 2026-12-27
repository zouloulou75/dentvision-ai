"""Tabular baseline tests on a synthetic, explicitly fake dataset.

The rows below are generated for testing the code path only; they are not
dental observations and must never be used as project data.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.tabular_baseline import DENTEX_OPTIONS, main, split_rows, train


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


@pytest.fixture()
def dentex_like_csv(tmp_path):
    """Fake rows with the DENTEX columns: 40 radiographs, 5 teeth each."""
    rng = np.random.default_rng(0)
    n = 200
    numeric = set(DENTEX_OPTIONS["features"]) - set(DENTEX_OPTIONS["categorical"])
    df = pd.DataFrame({name: rng.normal(size=n) for name in sorted(numeric)})
    df["annotation_id"] = range(n)
    df["file_name"] = np.repeat([f"img_{i}.png" for i in range(40)], 5)
    df["partition"] = np.where(np.arange(n) < 150, "train", "dev")
    df["quadrant"] = 1
    df["tooth_number"] = np.tile([1, 2, 3, 4, 5], 40)
    df["fdi_tooth"] = 10 + df["tooth_number"]
    df["diagnosis"] = np.tile(["Caries", "Impacted", "Deep Caries", "Caries"], 50)
    df.loc[1, "fdi_tooth"] = df.loc[0, "fdi_tooth"]  # one tooth, two diagnoses
    path = tmp_path / "dentex_like.csv"
    df.to_csv(path, index=False)
    return path


def test_dentex_rules(dentex_like_csv, tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    args = ["--dentex", "--csv", str(dentex_like_csv)]
    args += ["--output", str(tmp_path / "r.json"), "--model-output", str(model_path)]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    # both rows of the ambiguous tooth go; the project's partition is kept
    assert report["rows"] == {"read": 200, "excluded": 2, "train": 148, "test": 50}
    assert report["majority_reference"]["class"] == "Caries"
    bundle = joblib.load(model_path)
    for column in ("annotation_id", "partition", "file_name", "fdi_tooth"):
        assert column not in bundle["features"]
    assert bundle["categories"]["tooth_number"] == ["1", "2", "3", "4", "5"]
    assert bundle["status"] == "candidate"
    classifier = bundle["pipeline"].named_steps["classifier"]
    assert classifier.class_weight == "balanced"


def test_partition_sharing_a_radiograph_is_rejected(dentex_like_csv, tmp_path):
    df = pd.read_csv(dentex_like_csv)
    df.loc[len(df) - 1, ["file_name", "fdi_tooth"]] = ["img_5.png", 18]
    df.to_csv(dentex_like_csv, index=False)
    with pytest.raises(ValueError, match="both train and dev"):
        train(dentex_like_csv, "diagnosis", tmp_path / "r.json", **DENTEX_OPTIONS)


def test_cli_requires_csv_and_target_without_dentex():
    with pytest.raises(SystemExit):
        main([])
