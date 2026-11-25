"""Check that this machine can run the DentVision pipeline (run from the repo root).

Reports Python, packages, CPU, RAM, disk, GPU / CUDA and Git, and exits 1 when
a requirement is not met. Installs nothing, changes nothing.

Examples::

    python scripts/check_environment.py
    python scripts/check_environment.py --require-gpu --min-disk-gb 10 --json env.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.environment import describe, problems  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Print the environment; return 1 when a requirement is not met."""
    parser = argparse.ArgumentParser(description="Check the training environment.")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--min-disk-gb", type=float, default=6.0)
    parser.add_argument("--min-ram-gb", type=float, default=8.0)
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    args = parser.parse_args(argv)
    info = describe(Path("."))
    found = problems(info, args.require_gpu, args.min_disk_gb, args.min_ram_gb)
    report = {
        **info,
        "requirements": {
            "gpu": args.require_gpu,
            "min_disk_gb": args.min_disk_gb,
            "min_ram_gb": args.min_ram_gb,
        },
        "problems": found,
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    gpu = info["gpu"]
    devices = ", ".join(f"{d['name']} ({d['memory_gb']} GB)" for d in gpu["devices"])
    print(f"Python {info['python']} on {info['platform']}, {info['cpu_count']} CPUs")
    print(f"RAM {info['ram_gb']['available']} / {info['ram_gb']['total']} GB available")
    print(f"Disk free {info['disk_free_gb']} GB")
    print(f"GPU {devices or 'none'}; CUDA usable: {gpu['cuda_available']}")
    print(f"Git {info['git_commit']}")
    installed = {k: v for k, v in info["packages"].items() if v}
    print(f"Packages {installed}")
    for problem in found:
        print(f"PROBLEM: {problem}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
