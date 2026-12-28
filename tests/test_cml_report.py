import importlib.util
import json
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cml_report", REPO / "scripts" / "cml_report.py"
)
cml_report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cml_report)


def test_report_counts_tests_and_coverage(tmp_path):
    junit, coverage = tmp_path / "junit.xml", tmp_path / "coverage.json"
    junit.write_text(
        '<testsuites><testsuite tests="10" failures="2" errors="1" skipped="3"/>'
        "</testsuites>"
    )
    coverage.write_text('{"totals": {"percent_covered": 81.26}}')
    lines = cml_report.test_lines(junit, coverage)
    assert lines[-1] == "| 4 | 2 | 1 | 3 | 81.3 % |"


def test_report_says_when_tests_did_not_run(tmp_path):
    lines = cml_report.test_lines(tmp_path / "absent.xml", tmp_path / "absent.json")
    assert "did not run" in lines[-1]


def test_models_are_compared_with_base_and_target():
    current = {"yolo": {"model": "m", "metrics": {"mAP50": 0.5, "recall": 0.9}}}
    base = {"yolo": {"metrics": {"mAP50": 0.45}}}
    lines = cml_report.model_lines(current, base, {"yolo": {"mAP50": 0.8}})
    assert "| mAP50 | 0.500 | +0.050 | 0.80 | no |" in lines
    assert "| recall | 0.900 | new | - | - |" in lines


def test_main_writes_report_without_base_file(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    output = tmp_path / "report.md"
    args = ["--base-ref", "no-such-ref", "--output", str(output)]
    assert cml_report.main(args + ["--junit", str(tmp_path / "absent.xml")]) == 0
    text = output.read_text(encoding="utf-8")
    assert "| macro_f1 |" in text and "| mAP50 |" in text


@pytest.mark.parametrize(
    "name, pointer",
    [
        ("tabular", "tabular/model.joblib.dvc"),
        ("yolo", "yolo/best.pt.dvc"),
        ("teeth", "yolo_teeth/best.pt.dvc"),
    ],
)
def test_metrics_belong_to_the_served_model(name, pointer):
    """A new model version must come with its own metrics."""
    metrics = json.loads((REPO / cml_report.METRICS).read_text(encoding="utf-8"))
    dvc = yaml.safe_load((REPO / "models" / pointer).read_text(encoding="utf-8"))
    assert metrics[name]["dvc_md5"] == dvc["outs"][0]["md5"]
