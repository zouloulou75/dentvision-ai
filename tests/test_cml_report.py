from src.monitoring.cml_report import build, change


def test_big_loss_is_flagged():
    assert change(0.50, 0.56) == "-0.060 ⚠️"


def test_small_loss_is_not_flagged():
    assert "⚠️" not in change(0.55, 0.56)


def test_new_model_has_nothing_to_compare():
    assert change(0.50, None) == "nouveau"


def test_report_contains_scores_and_coverage():
    coverage = {"totals": {"percent_covered": 98.4}}
    text = build({"yolo": {"mAP50": 0.474}}, {}, coverage)
    assert "98.4 %" in text
    assert "| yolo | mAP50 | 0.474 | nouveau |" in text
