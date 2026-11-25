"""Decode PNGs straight from a ZIP archive, in memory, and hash them.

Nothing is extracted to disk: each image is read, decoded, reduced to a small
result (a hash, a few statistics) and released. Used for near-duplicate
detection and per-image statistics.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TypeVar

import numpy as np
from PIL import Image

T = TypeVar("T")


def dhash(image: Image.Image, hash_size: int = 16) -> int:
    """Difference hash: sign of horizontal gradients on a greyscale thumbnail.

    Returns an integer of ``hash_size ** 2`` bits. Robust to re-encoding,
    small resizes and global brightness changes; not to crops or rotations.
    """
    small = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return (a ^ b).bit_count()


def _apply(job: tuple[Path, list[str], Callable[..., T], bool]) -> list[tuple[str, T]]:
    zip_path, members, func, with_member = job
    with zipfile.ZipFile(zip_path) as archive:
        results = []
        for member in members:
            with Image.open(io.BytesIO(archive.read(member))) as image:
                value = func(member, image) if with_member else func(image)
                results.append((member, value))
        return results


def map_zip_images(
    zip_path: Path,
    members: list[str],
    func: Callable[..., T],
    workers: int = 1,
    with_member: bool = False,
) -> dict[str, T]:
    """Apply ``func(image)`` (or ``func(member, image)``) to each image in memory.

    ``func`` must be picklable (a module-level function or ``functools.partial``)
    when ``workers`` > 1, since images are then decoded in separate processes.
    """
    if workers <= 1 or len(members) < 2:
        return dict(_apply((zip_path, members, func, with_member)))
    chunks = [members[i::workers] for i in range(workers)]
    jobs = [(zip_path, chunk, func, with_member) for chunk in chunks if chunk]
    with ProcessPoolExecutor(len(jobs)) as pool:
        return {m: value for part in pool.map(_apply, jobs) for m, value in part}
