"""Build the Markdown report that CML posts on each pull request.

Example::

    python -m src.monitoring.cml_report --coverage coverage.json --base base.json
"""

import argparse
import json
from pathlib import Path

ALERT = 0.02  # a score that loses more than this is flagged


def read(path: Path) -> dict:
    """Content of a JSON file; empty when the file is missing or empty."""
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def change(new: float, old: float | None) -> str:
    """Difference with main, in words when there is nothing to compare."""
    if old is None:
        return "nouveau"
    difference = new - old
    if abs(difference) < 0.0005:
        return "="
    flag = " ⚠️" if difference < -ALERT else ""
    return f"{difference:+.3f}{flag}"


def build(models: dict, base: dict, coverage: dict) -> str:
    """Return the whole report."""
    lines = ["## Rapport automatique", ""]
    if coverage:
        percent = coverage["totals"]["percent_covered"]
        lines += [f"**Couverture des tests :** {percent:.1f} % (minimum 75 %)", ""]
    lines += ["| Modèle | Score sur Dev | Valeur | Écart avec main |"]
    lines += ["|---|---|---|---|"]
    for model, scores in models.items():
        for name, value in scores.items():
            old = base.get(model, {}).get(name)
            lines.append(f"| {model} | {name} | {value:.3f} | {change(value, old)} |")
    lines += ["", "Modèles candidats, sans validation clinique."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("metrics/models.json"))
    parser.add_argument("--base", type=Path, default=Path("base.json"))
    parser.add_argument("--coverage", type=Path, default=Path("coverage.json"))
    parser.add_argument("--output", type=Path, default=Path("report.md"))
    args = parser.parse_args()
    report = build(read(args.models), read(args.base), read(args.coverage))
    args.output.write_text(report, encoding="utf-8")
