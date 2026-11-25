"""End-to-end CPU smoke test of the YOLO pipeline (Mission 3B.2).

Default is a dry run: every step is checked or planned, nothing is
downloaded, materialised or trained. ``--execute`` runs the real smoke test
(1 epoch, 16 + 8 radiographs) and stops at the first blocking step.

Steps: environment, disk, dependencies, weights, smoke dataset, training,
evaluation, MLflow, artifacts, report (reports/smoke_test_report.{json,md}).

Examples::

    python scripts/run_smoke_test.py                      # dry run
    python scripts/run_smoke_test.py --execute            # after authorisation
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.data.materialize_yolo import (  # noqa: E402
    DEFAULT_MIN_FREE_GB,
    disk_check,
    estimate_bytes,
    materialize,
    plan,
)
from src.models.train_yolo import run_name, train  # noqa: E402
from src.models.yolo_common import load_config  # noqa: E402
from src.utils.environment import describe  # noqa: E402

REQUIRED = ("torch", "torchvision", "ultralytics", "mlflow")
ENV_BUDGET_GB = 2.5  # estimated size of the smoke-cpu environment if not installed yet


def step(name: str, status: str, detail: Any) -> dict[str, Any]:
    """One report entry; status is ok, planned, blocked or failed."""
    return {"step": name, "status": status, "detail": detail}


def dependency_check() -> dict[str, Any]:
    """Which required packages are importable, and whether torch/torchvision match."""
    versions = {}
    for name in REQUIRED:
        if importlib.util.find_spec(name) is None:
            versions[name] = None
        else:
            versions[name] = importlib.metadata.version(name)
    missing = [name for name, version in versions.items() if version is None]
    if missing:
        return step(
            "dependencies", "blocked", {"versions": versions, "missing": missing}
        )
    torch_minor = int(versions["torch"].split(".")[1])
    vision_minor = int(versions["torchvision"].split(".")[1])
    if vision_minor != torch_minor + 15:  # torchvision 0.N is built for torch 2.(N-15)
        return step("dependencies", "blocked", {"versions": versions, "mismatch": True})
    return step("dependencies", "ok", {"versions": versions})


def run(
    root: Path, execute: bool, allow_download: bool, environment: dict[str, Any] | None
) -> dict[str, Any]:
    """Run (or plan) every step; returns the report."""
    dataset = yaml.safe_load(
        (root / "configs/dataset.yaml").read_text(encoding="utf-8")
    )
    config = load_config(root / "configs/yolo_baseline.yaml", root=root)
    env = environment or describe(root)
    steps = [
        step(
            "environment",
            "ok",
            {k: env[k] for k in ("python", "cpu_count", "ram_gb", "gpu", "git_commit")},
        )
    ]

    entries = plan(dataset, root, {"benchmark": 0, **config["smoke"]["images"]})
    dataset_dir = root / config["smoke"]["dataset_dir"]
    already = (dataset_dir / "images" / "train").is_dir()
    deps = dependency_check()
    needed = (0 if already else estimate_bytes(entries)) + (
        0 if deps["status"] == "ok" else ENV_BUDGET_GB * 1e9
    )
    margin = dataset.get("storage", {}).get("min_free_gb", DEFAULT_MIN_FREE_GB)
    fits, message = disk_check(dataset_dir, int(needed), margin)
    steps.append(step("disk", "ok" if fits else "blocked", message))
    steps.append(deps)

    weights = root / config["weights_dir"] / config["model"]
    if weights.is_file():
        steps.append(step("weights", "ok", str(weights)))
    elif allow_download:
        steps.append(
            step("weights", "planned", f"{config['model']} will be downloaded")
        )
    else:
        steps.append(
            step("weights", "blocked", f"{weights} absent; download not allowed")
        )

    covered = {
        p: sorted({c for e in entries if e["partition"] == p for c in e["classes"]})
        for p in ("train", "dev")
    }
    counts = {p: sum(e["partition"] == p for e in entries) for p in ("train", "dev")}
    detail = {"radiographs": counts, "classes": covered, "path": str(dataset_dir)}
    if not execute:
        steps.append(step("smoke_dataset", "ok" if already else "planned", detail))
        training_plan = train(config, "smoke", dry_run=True, root=root, environment=env)
        steps.append(step("training", "planned", training_plan["arguments"]))
        steps.append(
            step("evaluation", "planned", "evaluate_yolo on the dev partition")
        )
        steps.append(
            step(
                "mlflow",
                "planned",
                {
                    "tracking_uri": config["mlflow"]["tracking_uri"],
                    "experiment": config["experiment_name"],
                    "registry": "candidate alias only, no promotion",
                },
            )
        )
        run_dir = Path(config["project"]) / run_name(config, "smoke")
        expected = [
            str(run_dir / f)
            for f in ("weights/best.pt", "weights/last.pt", "results.csv")
        ]
        steps.append(step("artifacts", "planned", expected))
    else:
        steps += execute_steps(
            root, config, entries, dataset_dir, already, allow_download, steps
        )
    blocked = [s["step"] for s in steps if s["status"] in ("blocked", "failed")]
    return {
        "mode": "execute" if execute else "dry-run",
        "status": "BLOCKED" if blocked else ("PASSED" if execute else "READY"),
        "blocked_steps": blocked,
        "steps": steps,
        "note": "technical smoke test only; no clinical meaning",
    }


def execute_steps(
    root: Path,
    config: dict[str, Any],
    entries: list[dict[str, Any]],
    dataset_dir: Path,
    already: bool,
    allow_download: bool,
    done: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Real smoke run; stops at the first blocking step (never run in Mission 3B.1)."""
    if any(s["status"] == "blocked" for s in done):
        return []
    from src.models.evaluate_yolo import evaluate
    from src.models.tracking import MlflowTracker, register_candidate

    steps = []
    if not already:
        materialize(entries, dataset_dir)
    steps.append(step("smoke_dataset", "ok", str(dataset_dir)))
    if allow_download:
        config["allow_weights_download"] = True
    tracker = MlflowTracker(config["experiment_name"], config["mlflow"]["tracking_uri"])
    summary = train(config, "smoke", root=root, tracker=tracker)
    steps.append(
        step("training", "ok", {k: summary[k] for k in ("run_id", "save_dir")})
    )
    best = Path(summary["save_dir"]) / "weights" / "best.pt"
    smoke = dict(config, dataset_dir=config["smoke"]["dataset_dir"])
    report = evaluate(smoke, best, "dev", root=root, tracker=tracker)
    steps.append(step("evaluation", "ok", report["overall"]))
    import mlflow

    version = register_candidate(
        mlflow.MlflowClient(),
        config["mlflow"]["registered_model_name"],
        summary["run_id"],
    )
    steps.append(
        step("mlflow", "ok", {"run_id": summary["run_id"], "candidate": version})
    )
    files = [best, best.with_name("last.pt"), Path(summary["save_dir"]) / "results.csv"]
    missing = [str(f) for f in files if not f.is_file()]
    steps.append(
        step("artifacts", "failed" if missing else "ok", missing or "all present")
    )
    return steps


def markdown(report: dict[str, Any]) -> str:
    """Human-readable version of the report."""
    lines = [
        f"# Smoke test — {report['mode']} — {report['status']}",
        "",
        "| Step | Status | Detail |",
        "|---|---|---|",
    ]
    for item in report["steps"]:
        detail = json.dumps(item["detail"], default=str)
        lines.append(f"| {item['step']} | {item['status']} | {detail[:160]} |")
    return "\n".join(lines + ["", report["note"]]) + "\n"


def main(argv: list[str] | None = None, root: Path = Path(".")) -> int:
    """Write the report; return 1 when a step is blocked or failed."""
    parser = argparse.ArgumentParser(description="CPU smoke test of the YOLO pipeline.")
    parser.add_argument("--execute", action="store_true", help="run for real")
    parser.add_argument(
        "--allow-weights-download",
        action="store_true",
        help="only after the weights licence has been accepted",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/smoke_test_report")
    )
    args = parser.parse_args(argv)
    report = run(root, args.execute, args.allow_weights_download, None)
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    for item in report["steps"]:
        print(f"{item['status']:>8}  {item['step']}")
    print(f"status: {report['status']} -> {output}.json / .md")
    return 1 if report["blocked_steps"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
