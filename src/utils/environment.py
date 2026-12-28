"""Describe the machine a run happens on: Python, packages, CPU, RAM, disk, GPU, Git.

Standard library only; torch is used when it is importable, to report CUDA.
Nothing is installed or modified.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

PACKAGES = (
    "torch",
    "torchvision",
    "ultralytics",
    "mlflow",
    "numpy",
    "pillow",
    "pyyaml",
    "dvc",
    "prefect",
)


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    """Installed version of each package, or None when absent."""
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def memory_gb(meminfo: Path = Path("/proc/meminfo")) -> dict[str, float | None]:
    """Total and available RAM in GB (Linux /proc/meminfo); Windows fallback."""
    try:
        lines = meminfo.read_text(encoding="utf-8").splitlines()
    except OSError:
        if meminfo != Path("/proc/meminfo") or os.name != "nt":
            return {"total": None, "available": None}
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return {
                "total": round(status.ullTotalPhys / 1e9, 1),
                "available": round(status.ullAvailPhys / 1e9, 1),
            }
        except Exception:
            return {"total": None, "available": None}
    kb = {
        line.split(":")[0]: int(line.split()[1])
        for line in lines
        if len(line.split()) > 1
    }
    return {
        "total": round(kb.get("MemTotal", 0) / 1024**2, 1),
        "available": round(kb.get("MemAvailable", 0) / 1024**2, 1),
    }


def disk_free_gb(path: Path = Path(".")) -> float:
    """Free space, in GB, on the filesystem holding ``path``."""
    return round(shutil.disk_usage(path).free / 1e9, 1)


def gpu_info() -> dict[str, Any]:
    """CUDA status through torch when installed, else through nvidia-smi."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "cuda_version": None,
        "devices": [],
    }
    if importlib.util.find_spec("torch"):
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            info["devices"].append(
                {"name": props.name, "memory_gb": round(props.total_memory / 1e9, 1)}
            )
    elif shutil.which("nvidia-smi"):
        query = [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
        output = subprocess.run(query, capture_output=True, text=True, timeout=30)
        for line in output.stdout.strip().splitlines():
            name, memory_mib = (part.strip() for part in line.split(","))
            info["devices"].append(
                {"name": name, "memory_gb": round(float(memory_mib) / 1024, 1)}
            )
        info["note"] = "torch not installed: CUDA usability not verified"
    return info


def git_commit(path: Path = Path(".")) -> str:
    """Current commit, or the reason it is unavailable."""
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable (git not found)"
    return (
        result.stdout.strip()
        if result.returncode == 0
        else "unavailable (no git repository)"
    )


def describe(path: Path = Path(".")) -> dict[str, Any]:
    """Everything a run report needs to be reproduced elsewhere."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": memory_gb(),
        "disk_free_gb": disk_free_gb(path),
        "gpu": gpu_info(),
        "packages": package_versions(),
        "git_commit": git_commit(path),
    }


def problems(
    info: dict[str, Any], require_gpu: bool, min_disk_gb: float, min_ram_gb: float
) -> list[str]:
    """Unmet requirements, as readable sentences (empty when all is fine)."""
    found = []
    if require_gpu and not info["gpu"]["devices"]:
        found.append("no NVIDIA GPU detected")
    if require_gpu and info["gpu"]["devices"] and not info["gpu"]["cuda_available"]:
        found.append("GPU present but CUDA not usable from torch")
    if info["disk_free_gb"] < min_disk_gb:
        found.append(f"only {info['disk_free_gb']} GB free, {min_disk_gb} GB required")
    available = info["ram_gb"]["available"]
    if available is not None and available < min_ram_gb:
        found.append(f"only {available} GB RAM available, {min_ram_gb} GB required")
    return found
