"""Comparison tests on a synthetic, explicitly fake dataset."""

import json

import joblib
import pandas as pd

from src.models import compare_tabular
from src.models.compare_tabular import compare, main

FAST = ("logistic-regression", "random-forest-leaf20")


def test_best_cross_validated_model_is_saved(
    dentex_like_csv, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(compare_tabular, "CANDIDATES", FAST)
    output, model = tmp_path / "comparison.json", tmp_path / "model.joblib"
    args = ["--csv", str(dentex_like_csv), "--output", str(output)]
    assert main(args + ["--model-output", str(model)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == json.loads(output.read_text(encoding="utf-8"))
    scores = {k: v["cv_macro_f1_mean"] for k, v in summary["models"].items()}
    assert set(scores) == set(FAST)
    assert summary["selected"] == max(scores, key=scores.get)
    assert joblib.load(model)["classifier"] == summary["selected"]


def test_dev_rows_do_not_influence_the_choice(dentex_like_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(compare_tabular, "CANDIDATES", FAST)
    before = compare(dentex_like_csv, tmp_path / "a.json", tmp_path / "a.joblib")
    df = pd.read_csv(dentex_like_csv)
    dev = df["partition"] == "dev"
    df.loc[dev, "diagnosis"] = df.loc[dev, "diagnosis"].to_numpy()[::-1]
    df.to_csv(dentex_like_csv, index=False)
    after = compare(dentex_like_csv, tmp_path / "b.json", tmp_path / "b.joblib")
    assert before["selected"] == after["selected"]
    for name in FAST:
        for key in ("cv_macro_f1_mean", "cv_balanced_accuracy_mean"):
            assert before["models"][name][key] == after["models"][name][key]
