"""Quality gate and challenger training, on synthetic rows."""

import joblib
import pytest

from src.models import compare_tabular
from src.models.retrain import dev_scores, quality_gate, train_challenger


def scores(macro_f1, data="new", **recall):
    return {"macro_f1": macro_f1, "recall": recall, "data_sha256": data}


def test_first_model_is_accepted():
    assert quality_gate(None, scores(0.1))["accepted"]


def test_clearly_better_model_is_accepted():
    current = scores(0.50, "old", Caries=0.7, Impacted=0.8)
    gate = quality_gate(current, scores(0.55, Caries=0.66, Impacted=0.9))
    assert gate == {"accepted": True, "reasons": []}


def test_small_gain_is_refused():
    gate = quality_gate(scores(0.50, "old", Caries=0.7), scores(0.505, Caries=0.7))
    assert not gate["accepted"]
    assert "macro-F1 gain +0.005" in gate["reasons"][0]


def test_better_average_cannot_hide_a_missed_diagnosis():
    current = scores(0.50, "old", Caries=0.7, Periapical=0.8)
    gate = quality_gate(current, scores(0.60, Caries=0.9, Periapical=0.4))
    assert not gate["accepted"]
    assert gate["reasons"] == ["recall of Periapical falls from 0.80 to 0.40"]


def test_identical_data_are_reported():
    same = scores(0.5, "old", Caries=0.7)
    assert "new annotations are needed" in quality_gate(same, same)["reasons"][-1]


def test_challenger_is_trained_and_scored(dentex_like_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(compare_tabular, "CANDIDATES", ("logistic-regression",))
    path = tmp_path / "challenger.joblib"
    result = train_challenger(dentex_like_csv, path, tmp_path / "out" / "report.json")
    assert joblib.load(path)["status"] == "candidate"
    assert result == dev_scores(path, dentex_like_csv)
    assert result["classifier"] == "logistic-regression"
    assert 0 <= result["macro_f1"] <= 1
    assert result["recall"] and max(result["recall"].values()) <= 1
    assert result["macro_f1"] == pytest.approx(joblib.load(path)["metrics"]["macro_f1"])
