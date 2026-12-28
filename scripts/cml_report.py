"""Write the Markdown report that CML posts on each pull request.

Tests and coverage come from the current CI run. The Dev metrics of the served
models come from ``metrics/dev_metrics.json``: CI has neither DENTEX nor the
weights, so they are measured beforehand, not recomputed here.

Example::

    python scripts/cml_report.py --base-ref HEAD^1 --output report.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

METRICS = "metrics/dev_metrics.json"


def test_lines(junit: Path, coverage: Path) -> list[str]:
    """Test counts and coverage, or a clear message when they are missing."""
    lines = ["## Tests", ""]
    if not junit.is_file():
        return lines + ["**Tests did not run**: see the CI log."]
    suites = ET.parse(junit).getroot().findall("testsuite")
    total, failed, errors, skipped = (
        sum(int(suite.get(key, 0)) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    )
    passed = total - failed - errors - skipped
    lines += ["| Passed | Failed | Errors | Skipped | Coverage |"]
    lines += ["|---|---|---|---|---|"]
    percent = "not measured"
    if coverage.is_file():
        totals = json.loads(coverage.read_text(encoding="utf-8"))["totals"]
        percent = f"{totals['percent_covered']:.1f} %"
    return lines + [f"| {passed} | {failed} | {errors} | {skipped} | {percent} |"]


def load_base(ref: str) -> dict[str, Any]:
    """Metrics file of the target branch; empty if it does not have one yet."""
    result = subprocess.run(
        ["git", "show", f"{ref}:{METRICS}"], capture_output=True, text=True
    )
    return json.loads(result.stdout) if result.returncode == 0 else {}


def load_targets() -> dict[str, dict[str, float]]:
    """Champion targets of each served model."""
    tabular = yaml.safe_load(Path("configs/tabular_champion.yaml").read_text("utf-8"))
    yolo = yaml.safe_load(Path("configs/yolo_champion.yaml").read_text("utf-8"))
    return {"tabular": tabular["targets"], "yolo": yolo["targets"]}


def model_lines(
    current: dict[str, Any], base: dict[str, Any], targets: dict[str, Any]
) -> list[str]:
    """One table per served model: value, change from the target branch, target."""
    lines = ["## Served models (Dev partition)"]
    for name, entry in current.items():
        lines += ["", f"**{name}**: {entry['model']}", ""]
        lines += [
            "| Metric | Value | Change | Champion target | Met |",
            "|---|---|---|---|---|",
        ]
        before = base.get(name, {}).get("metrics", {})
        for metric, value in entry["metrics"].items():
            change = f"{value - before[metric]:+.3f}" if metric in before else "new"
            target = targets.get(name, {}).get(metric)
            goal = "-" if target is None else f"{target:.2f}"
            met = "-" if target is None else ("yes" if value >= target else "no")
            lines.append(f"| {metric} | {value:.3f} | {change} | {goal} | {met} |")
    note = (
        "Academic objectives on Dev, measured before this run; no clinical validation."
    )
    return lines + ["", note]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="CML pull request report.")
    parser.add_argument("--junit", type=Path, default=Path("junit.xml"))
    parser.add_argument("--coverage", type=Path, default=Path("coverage.json"))
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--output", type=Path, default=Path("report.md"))
    args = parser.parse_args(argv)
    current = json.loads(Path(METRICS).read_text(encoding="utf-8"))
    lines = ["# DentVision AI: CML report", ""]
    lines += test_lines(args.junit, args.coverage) + [""]
    lines += model_lines(current, load_base(args.base_ref), load_targets())
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
