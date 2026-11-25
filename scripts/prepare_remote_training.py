"""Prepare a self-contained bundle for training on a remote GPU (Colab, Kaggle, server).

The bundle is a .zip (images stored without recompression) that unzips into the
repository layout:

- data/processed/yolo_dataset/ (or yolo_smoke/): images and YOLO labels for the
  train, dev and benchmark partitions;
- data/splits/: manifests, reports and dataset fingerprint;
- src/, scripts/, configs/, notebooks/, pyproject.toml: the project code.

Nothing is uploaded: transferring radiographs to a third-party platform is a
manual, human decision taken after the licence review (docs/14-LICENCES.md).
Without --write only the plan, the size and the disk check are shown.

Examples::

    python scripts/prepare_remote_training.py
    python scripts/prepare_remote_training.py --smoke --write --licence-reviewed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.data.materialize_yolo import (  # noqa: E402
    DEFAULT_MIN_FREE_GB,
    disk_check,
    estimate_bytes,
    materialize,
    plan,
)

CODE_PATTERNS = (
    "src/**/*.py",
    "scripts/*.py",
    "configs/*.yaml",
    "notebooks/*.ipynb",
    "pyproject.toml",
    "data/splits/*",
)


def code_files(root: Path) -> dict[str, Path]:
    """Project files to ship next to the data, keyed by their path in the bundle."""
    files = {}
    for pattern in CODE_PATTERNS:
        for path in sorted(root.glob(pattern)):
            if path.is_file() and "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = path
    return files


def main(argv: list[str] | None = None, root: Path = Path(".")) -> int:
    """Show the plan; with --write and --licence-reviewed, build the bundle.

    Returns 0 on success or plan only, 1 when disk space is short, 2 when the
    licence review has not been confirmed.
    """
    parser = argparse.ArgumentParser(description="Build the remote training bundle.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument(
        "--yolo-config", type=Path, default=Path("configs/yolo_baseline.yaml")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="small deterministic subset"
    )
    parser.add_argument("--write", action="store_true", help="build the bundle")
    parser.add_argument(
        "--licence-reviewed",
        action="store_true",
        help="confirm the dataset licence and authorisations allow this transfer",
    )
    parser.add_argument(
        "--margin-gb",
        type=float,
        help="free space to keep (default: storage.min_free_gb)",
    )
    args = parser.parse_args(argv)
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    yolo = yaml.safe_load((root / args.yolo_config).read_text(encoding="utf-8"))
    kind = "smoke" if args.smoke else "full"
    limits = {"benchmark": 0, **yolo["smoke"]["images"]} if args.smoke else None
    dataset_dir = yolo["smoke"]["dataset_dir"] if args.smoke else yolo["dataset_dir"]
    output = args.output or root / f"build/dentvision_remote_bundle_{kind}.zip"
    entries = plan(config, root, limits)
    extra = code_files(root)
    needed = estimate_bytes(entries) + sum(p.stat().st_size for p in extra.values())
    margin = args.margin_gb
    if margin is None:
        margin = config.get("storage", {}).get("min_free_gb", DEFAULT_MIN_FREE_GB)
    fits, message = disk_check(output, needed, margin)
    counts = {
        p: sum(e["partition"] == p for e in entries)
        for p in ("train", "dev", "benchmark")
    }
    print(f"{kind} bundle -> {output}")
    print(f"radiographs {counts}; {len(extra)} code / config files; {message}")
    if not args.write:
        print("Plan only. Add --write --licence-reviewed to build the bundle.")
        return 0
    if not args.licence_reviewed:
        print("REFUSED: confirm the licence review first (--licence-reviewed).")
        return 2
    if not fits:
        print("REFUSED: not enough free disk space.")
        return 1
    fingerprint_path = root / config["split"]["output_dir"] / "dataset_fingerprint.json"
    fingerprint = json.loads(fingerprint_path.read_text(encoding="utf-8"))
    summary = materialize(
        entries,
        output,
        extra_files=extra,
        manifest={
            "kind": kind,
            "dataset_version": fingerprint["dataset_version"],
            "licence_reviewed": True,
            "note": "research prototype; not a medical device",
        },
        prefix=f"{dataset_dir}/",
    )
    print(f"written {output}: {summary['radiographs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
