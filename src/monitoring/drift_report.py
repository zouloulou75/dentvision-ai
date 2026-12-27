"""Self-contained HTML page of a drift report: statistics only, no radiograph."""

from __future__ import annotations

from html import escape
from typing import Any

STYLE = """
:root{--bg:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--line:#e7e7e7;
--ref:#257de0;--cur:#f47230;--bad:#dc3c3d;--good:#006c10}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;
--soft:#9c9c9c;--line:#303030;--ref:#338ced;--cur:#e76624;--bad:#eb6263;--good:#53c556}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.5 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:32px 20px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:32px 0 12px}
p{margin:4px 0;max-width:75ch}.soft{color:var(--soft)}
.verdict{font-size:22px;font-weight:600;margin:20px 0 4px}
.bad{color:var(--bad)}.good{color:var(--good)}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:14px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;
white-space:nowrap;font-variant-numeric:tabular-nums}
th{color:var(--soft);font-weight:500}th:first-child,td:first-child,
th:nth-child(2),td:nth-child(2),th:last-child,td:last-child{text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
figure{margin:0;padding:12px;background:var(--card);border:1px solid var(--line);
border-radius:8px}figcaption{font-size:14px;margin-bottom:8px}
svg{display:block;width:100%}.ref{fill:var(--ref)}.cur{fill:var(--cur)}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 6px 0 0}
.range{display:flex;justify-content:space-between;font-size:12px;color:var(--soft)}
"""


def _number(value: float) -> str:
    return f"{value:.3f}".replace(".", ",") if value >= 0.001 else "< 0,001"


def _status(result: dict[str, Any]) -> str:
    if result["drift"]:
        return '<span class="bad">▲ Dérive</span>'
    return '<span class="good">✓ Stable</span>'


def _chart(result: dict[str, Any]) -> str:
    """Paired bars: share of each bin in the reference and in the new data."""
    top = max(result["reference"] + result["current"])
    width = 280 / len(result["bins"])
    bar = min(12, (width - 4) / 2)
    shapes = []
    pairs = zip(result["bins"], result["reference"], result["current"])
    for i, (label, old, new) in enumerate(pairs):
        left = i * width + (width - 2 * bar - 2) / 2
        shapes.append(
            f"<g><title>{escape(label)} : référence {old:.0%}, nouvelles {new:.0%}"
            f'</title><rect x="{i * width:.1f}" width="{width:.1f}" height="90" '
            'fill="transparent"/>'
        )
        for x, share, name in ((left, old, "ref"), (left + bar + 2, new, "cur")):
            height = 88 * share / top
            shapes.append(
                f'<rect class="{name}" x="{x:.1f}" y="{90 - height:.1f}" '
                f'width="{bar:.1f}" height="{height:.1f}" rx="1.5"/>'
            )
        shapes.append("</g>")
    if result["test"] == "KS":
        ends = [result["bins"][0], result["bins"][-1]]
    else:
        ends = result["bins"]
    axis = "".join(f"<span>{escape(end)}</span>" for end in ends)
    name = escape(result["variable"])
    return (
        f"<figure><figcaption>{name} · {_status(result)}</figcaption>"
        f'<svg viewBox="0 0 280 90" role="img" aria-label="Répartition de {name}">'
        f'{"".join(shapes)}</svg><div class="range">{axis}</div></figure>'
    )


def render(report: dict[str, Any]) -> str:
    """Return the page for a report of ``src.monitoring.drift.detect_drift``."""
    results = sorted(report["variables"], key=lambda r: r["psi"], reverse=True)
    limits, drifting = report["thresholds"], len(report["drifting_variables"])
    if report["drift_detected"]:
        verdict = '<p class="verdict bad">▲ Dérive détectée</p>'
    else:
        verdict = '<p class="verdict good">✓ Pas de dérive globale</p>'
    rows = "".join(
        f"<tr><td>{escape(r['variable'])}</td><td>{r['test']}</td>"
        f"<td>{_number(r['statistic'])}</td><td>{_number(r['p_corrected'])}</td>"
        f"<td>{_number(r['psi'])}</td><td>{_status(r)}</td></tr>"
        for r in results
    )
    missing = ""
    if report["not_compared"]:
        names = escape(", ".join(report["not_compared"]))
        missing = f'<p class="soft">Non comparées (absentes) : {names}.</p>'
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DentVision AI : dérive des données</title><style>{STYLE}</style></head>
<body><main><h1>Dérive des données</h1>
<p class="soft">Nouvelles données : {escape(report["source"])},
{report["current_radiographs"]} radiographies. Référence : partition Train,
{report["reference_radiographs"]} radiographies.</p>
{verdict}
<p>{drifting} variable(s) sur {len(results)} ont changé. L'alerte globale se déclenche
à partir de {limits["share_of_variables"]:.0%} des variables.</p>
<p class="soft">Une dérive signifie que les données ont changé, pas que le modèle est
devenu moins bon : cela se vérifie avec de nouvelles annotations d'experts.</p>
<h2>Résultat des tests</h2><div class="scroll"><table><thead><tr><th>Variable</th>
<th>Test</th><th>Statistique</th><th>p corrigée</th><th>PSI</th><th>Résultat</th></tr>
</thead><tbody>{rows}</tbody></table></div>
<p class="soft">Dérive si p corrigée (Bonferroni) &lt; {limits["alpha"]} et
PSI ≥ {limits["psi"]}. Variables numériques : une valeur par radiographie.</p>{missing}
<h2>Répartition des valeurs</h2>
<p class="soft"><span class="key" style="background:var(--ref)"></span>Référence
&nbsp; <span class="key" style="background:var(--cur)"></span>Nouvelles données.
Variables numériques : tranches définies par les déciles de la référence.</p>
<div class="grid">{"".join(_chart(r) for r in results)}</div></main></body></html>
"""
