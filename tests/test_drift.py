"""Drift tests on synthetic tables and generated images: no real radiograph."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.monitoring import drift


def table(seed, radiographs=200, shift=0.0, tooth=("7", "8")):
    """Three annotations per radiograph; image statistics repeated on each row."""
    rng = np.random.default_rng(seed)
    names = np.repeat([f"{seed}_{i}.png" for i in range(radiographs)], 3)
    rows = len(names)
    return pd.DataFrame(
        {
            "file_name": names,
            "img_mean_intensity": np.repeat(rng.normal(shift, 1, radiographs), 3),
            "roi_entropy": rng.normal(size=rows),
            "tooth_number": rng.choice(tooth, rows),
            "diagnosis": rng.choice(["Caries", "Impacted"], rows),
        }
    )


def by_name(report):
    return {result["variable"]: result for result in report["variables"]}


def test_psi_matches_a_hand_calculation():
    assert drift.psi(np.array([50, 50]), np.array([50, 50])) == 0
    # shares 0.5 / 0.5 against 0.8 / 0.2: 0.3 ln(1.6) - 0.3 ln(0.4) = 0.416
    big = drift.psi(np.array([5e6, 5e6]), np.array([8e6, 2e6]))
    assert big == pytest.approx(0.4159, abs=1e-3)
    assert np.isfinite(drift.psi(np.array([10, 0]), np.array([0, 10])))


def test_same_distribution_is_stable():
    report = drift.detect_drift(table(0), table(1))
    assert not report["drift_detected"]
    assert report["drifting_variables"] == []
    assert "box_cx_rel" in report["not_compared"]


def test_numeric_and_categorical_changes_are_found():
    report = drift.detect_drift(table(0), table(1, shift=1.5, tooth=("1", "8")))
    assert report["drifting_variables"] == ["img_mean_intensity", "tooth_number"]
    assert report["drift_detected"]
    results = by_name(report)
    assert results["img_mean_intensity"]["test"] == "KS"
    assert results["tooth_number"]["test"] == "Chi²"
    assert results["tooth_number"]["bins"] == ["1", "7", "8"]
    for result in results.values():
        assert sum(result["reference"]) == pytest.approx(1)
        assert sum(result["current"]) == pytest.approx(1)


def test_one_changed_variable_is_reported_without_a_global_alert():
    report = drift.detect_drift(table(0), table(1, shift=1.5))
    assert report["drifting_variables"] == ["img_mean_intensity"]
    assert not report["drift_detected"]


def test_repeated_rows_of_a_radiograph_do_not_add_evidence():
    reference, current = table(0), table(1, shift=0.2)
    repeated = pd.concat([current] * 20)
    name = "img_mean_intensity"
    once = by_name(drift.detect_drift(reference, current))[name]
    many = by_name(drift.detect_drift(reference, repeated))[name]
    assert many["p_value"] == pytest.approx(once["p_value"])


def test_unusable_inputs_are_refused():
    with pytest.raises(ValueError, match="At least 50 radiographs"):
        drift.detect_drift(table(0), table(1, radiographs=10))
    with pytest.raises(ValueError, match="No variable in common"):
        drift.detect_drift(table(0), table(1)[["file_name"]])


@pytest.fixture()
def project(tmp_path):
    """A folder of noise images and the reference table built from similar ones."""
    rng = np.random.default_rng(0)
    folders = {}
    for name in ("train", "new"):
        folders[name] = tmp_path / name
        folders[name].mkdir()
        for i in range(60):
            pixels = rng.normal(130, 30, (24, 40)) + rng.normal(0, 10)
            image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
            image.save(folders[name] / f"{i}.png")
    (folders["new"] / "notes.txt").write_text("ignored")
    frame = drift.image_table(folders["train"]).assign(partition="train")
    dev = drift.image_table(folders["new"]).assign(partition="dev")
    dev["file_name"] = "dev_" + dev["file_name"]
    pd.concat([frame, dev]).to_csv(tmp_path / "table.csv", index=False)
    return tmp_path


def run(project, *options):
    arguments = ["--table", str(project / "table.csv"), "--output", str(project)]
    assert drift.main([*arguments, *options]) == 0
    report = json.loads((project / "drift.json").read_text(encoding="utf-8"))
    return report, (project / "drift.html").read_text(encoding="utf-8")


def test_cli_on_dev_and_on_a_folder(project):
    report, page = run(project)
    assert not report["drift_detected"]
    assert "Pas de dérive globale" in page
    report, page = run(project, "--images", str(project / "new"))
    assert report["current_radiographs"] == 60
    assert not report["drift_detected"]


def test_cli_simulation_is_detected_and_labelled(project):
    options = ["--images", str(project / "new"), "--simulate", "dark"]
    report, page = run(project, *options)
    assert report["drift_detected"]
    assert "img_mean_intensity" in report["drifting_variables"]
    assert "Dérive détectée" in page and "dérive simulée : dark" in page


def test_cli_refuses_wrong_options(project):
    with pytest.raises(SystemExit):
        drift.main(["--simulate", "dark"])
    empty = project / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        run(project, "--images", str(empty))
