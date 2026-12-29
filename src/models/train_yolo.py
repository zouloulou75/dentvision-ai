"""Train a YOLO11 detector on the DentVision partitions (Ultralytics imported lazily).

Modes:
- ``smoke``: 1 epoch, small images, small deterministic subset; checks that the
  pipeline runs, nothing more.
- ``full``: complete training on a GPU; ``last.pt`` every epoch, extra
  checkpoints every ``save_period`` epochs; ``--resume`` continues an
  interrupted run.

Nothing is downloaded unless ``allow_weights_download`` is true. A finished
run is tracked in MLflow; registering or promoting it is a separate, human step.

Examples::

    python -m src.models.train_yolo --dry-run
    python -m src.models.train_yolo --mode smoke --device cpu
    python -m src.models.train_yolo --experiment yolo11s-comparison --resume
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from src.models.evaluate_yolo import learning_curves, summarize_metrics
from src.models.tracking import MlflowTracker, NullTracker, register_candidate
from src.models.yolo_common import (
    load_config,
    load_yolo_class,
    resolve_device,
    resolve_weights,
    write_data_yaml,
)
from src.utils.environment import describe

SMOKE_KEYS = ("epochs", "imgsz", "batch", "workers")
ARTIFACT_PATTERNS = ("results.csv", "args.yaml", "*.png")


def run_name(config: dict[str, Any], mode: str) -> str:
    """Run (and output folder) name; smoke runs never share a full run's folder."""
    return config["run_name"] + ("-smoke" if mode == "smoke" else "")


def training_arguments(
    config: dict[str, Any], mode: str, data_yaml: Path, device: str, root: Path
) -> dict[str, Any]:
    """Keyword arguments for ``YOLO.train``: train + augment, then mode overrides."""
    train = dict(config["train"])
    if mode == "smoke":
        train.update({key: config["smoke"][key] for key in SMOKE_KEYS})
    return {
        **train,
        **config["augment"],
        "data": str(data_yaml),
        "device": device,
        "project": str((root / config["project"]).resolve()),
        "name": run_name(config, mode),
        "exist_ok": True,
    }


def last_checkpoint(config: dict[str, Any], mode: str, root: Path) -> Path | None:
    """``last.pt`` of a previous run with the same name, if any."""
    path = root / config["project"] / run_name(config, mode) / "weights" / "last.pt"
    return path if path.is_file() else None


def resumable(checkpoint: Path) -> bool:
    """False for a finished run: Ultralytics strips the optimizer, sets epoch to -1."""
    import torch  # only reached on a real resume, where torch is installed

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)  # own run
    return state.get("optimizer") is not None and state.get("epoch", -1) >= 0


def check_resources(config: dict[str, Any], gpu: dict[str, Any], device: str) -> None:
    """Refuse experiments whose ``requires`` the machine cannot meet."""
    needed = config.get("requires", {}).get("min_gpu_memory_gb")
    if needed is None:
        return
    available = max((d["memory_gb"] for d in gpu.get("devices", [])), default=0)
    if device == "cpu" or available < needed:
        raise RuntimeError(
            f"{config['run_name']} needs a GPU with {needed} GB; "
            f"available: {available} GB"
        )


def _dataset_info(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Dataset fingerprint written by split_dataset ({} when not split yet)."""
    dataset = yaml.safe_load(
        (root / config["dataset_config"]).read_text(encoding="utf-8")
    )
    path = root / dataset["split"]["output_dir"] / "dataset_fingerprint.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def train(
    config: dict[str, Any],
    mode: str = "full",
    resume: bool = False,
    dry_run: bool = False,
    root: Path = Path("."),
    device: str | None = None,
    yolo_class: Any = None,
    tracker: Any = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare (and unless ``dry_run``, run) one training; returns a summary."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"unknown mode {mode!r}")
    env = environment or describe(root)
    chosen = resolve_device(
        device or config["train"]["device"], env["gpu"]["cuda_available"]
    )
    check_resources(config, env["gpu"], chosen)
    dataset_dir = root / (
        config["smoke"]["dataset_dir"] if mode == "smoke" else config["dataset_dir"]
    )
    ready = (dataset_dir / "images" / "train").is_dir()
    if not ready and not dry_run:
        raise FileNotFoundError(
            f"{dataset_dir}/images/train missing: run "
            "python -m src.data.materialize_yolo"
            + (" --smoke" if mode == "smoke" else "")
        )
    data_yaml = (
        write_data_yaml(dataset_dir, config["classes"])
        if ready
        else dataset_dir / "data_dev.yaml"
    )
    arguments = training_arguments(config, mode, data_yaml, chosen, root)
    checkpoint = last_checkpoint(config, mode, root)
    if checkpoint and not resume:
        raise FileExistsError(
            f"{checkpoint} exists: pass --resume to continue it, or change run_name "
            "(starting over would overwrite its checkpoints)"
        )
    plan = {
        "mode": mode,
        "device": chosen,
        "dataset_ready": ready,
        "resume_from": str(checkpoint) if resume and checkpoint else None,
        "arguments": arguments,
    }
    if dry_run:
        return plan
    if plan["resume_from"] and not resumable(checkpoint):
        # Ultralytics would silently start a new run on its default dataset (coco8)
        raise RuntimeError(
            f"{checkpoint} is a finished training: nothing to resume. Evaluate it, "
            "or change run_name to train again"
        )
    weights = (
        str(checkpoint) if resume and checkpoint else resolve_weights(config, root)
    )
    model = (yolo_class or load_yolo_class())(weights)
    fingerprint = _dataset_info(config, root)
    tracker = tracker or NullTracker()
    tags = {
        "mode": mode,
        "device": chosen,
        "git_commit": env["git_commit"],
        "dataset_version": fingerprint.get("dataset_version", "unknown"),
    }
    with tracker.run(run_name(config, mode), tags=tags) as run_id:
        tracker.log_params(
            {
                "model": config["model"],
                "mode": mode,
                "seed": config["train"]["seed"],
                "dataset_version": fingerprint.get("dataset_version", "unknown"),
                "split_sha256": fingerprint.get("split_sha256", "unknown"),
                "python": env["python"],
                "train": arguments,
            }
        )
        tracker.log_dict(env, "environment.json")
        tracker.log_dict(config, "config.yaml")
        tracker.log_dict(fingerprint, "dataset_fingerprint.json")
        start = time.perf_counter()
        results = (
            model.train(resume=True)
            if plan["resume_from"]
            else model.train(**arguments)
        )
        duration = time.perf_counter() - start
        save_dir = Path(model.trainer.save_dir)
        for epoch, values in learning_curves(save_dir / "results.csv"):
            tracker.log_metrics(values, step=epoch)
        metrics = (
            summarize_metrics(results, config["classes"]) if results is not None else {}
        )
        tracker.log_metrics(
            {"training_seconds": duration, **metrics.get("overall", {})}
        )
        tracker.log_metrics(
            {
                f"{name}/{metric}": value
                for name, values in metrics.get("per_class", {}).items()
                for metric, value in values.items()
            }
        )
        for pattern in ARTIFACT_PATTERNS:
            for path in sorted(save_dir.glob(pattern)):
                tracker.log_artifact(path, "training")
        if config["mlflow"]["log_checkpoints"]:
            for name in ("best.pt", "last.pt"):
                tracker.log_artifact(save_dir / "weights" / name, "weights")
    return {
        **plan,
        "run_id": run_id,
        "save_dir": str(save_dir),
        "training_seconds": duration,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train a YOLO11 detector.")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/yolo_baseline.yaml")
    )
    parser.add_argument(
        "--experiments", type=Path, default=Path("configs/yolo_experiments.yaml")
    )
    parser.add_argument("--experiment", help="name from configs/yolo_experiments.yaml")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--device", help="override train.device (auto, cpu, 0, ...)")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--seed", type=int, help="repeat an experiment: other seed, own run name"
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="track the run without making it the registry's candidate",
    )
    parser.add_argument(
        "--allow-weights-download",
        action="store_true",
        help="let Ultralytics fetch missing weights (only after the licence review)",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, args.experiments, args.experiment)
    if args.seed is not None:
        config["train"]["seed"] = args.seed
        config["run_name"] += f"-seed{args.seed}"
    if args.allow_weights_download:
        config["allow_weights_download"] = True
    tracker = (
        NullTracker()
        if args.no_mlflow or args.dry_run
        else MlflowTracker(config["experiment_name"], config["mlflow"]["tracking_uri"])
    )
    summary = train(
        config,
        args.mode,
        args.resume,
        args.dry_run,
        device=args.device,
        tracker=tracker,
    )
    register = args.mode == "full" and not args.no_register
    if register and isinstance(tracker, MlflowTracker):
        # "candidate" only: promotion to "champion" stays a human decision
        summary["candidate_version"] = register_candidate(
            tracker.mlflow.MlflowClient(),
            config["mlflow"]["registered_model_name"],
            summary["run_id"],
        )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
