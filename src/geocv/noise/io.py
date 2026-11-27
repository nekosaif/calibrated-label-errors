"""Minimal mask iterator protocol used by calibration.

``iter_masks(path)`` yields ``(tile_id, mask)`` pairs with ``mask`` a 2-D
integer array. This module implements it for a directory of ``.npy`` files
(tile_id = file stem, sorted). Real GEO-Bench-2 tortilla datasets are read by
``geocv.data``, which provides the same iterator; everything else raises
NotImplementedError.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np


class MaskIterator(Protocol):
    def __call__(self, path: str | os.PathLike) -> Iterator[tuple[str, np.ndarray]]: ...


def iter_masks(path: str | os.PathLike) -> Iterator[tuple[str, np.ndarray]]:
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.npy"))
        others = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".tif", ".tiff", ".tortilla"))
        if not files:
            if others:
                raise NotImplementedError(
                    f"{p} holds {others[0].suffix} masks; geocv.noise.io only reads a directory of .npy masks. "
                    "geocv.data provides the real iterator for GEO-Bench-2 tortilla/GeoTIFF datasets."
                )
            raise FileNotFoundError(f"no .npy masks in {p}")
        for f in files:
            arr = np.load(f, allow_pickle=False)
            if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"{f}: expected a 2-D integer mask, got {arr.shape} {arr.dtype}")
            yield f.stem, arr
        return
    if p.suffix.lower() in (".tortilla", ".tif", ".tiff", ".parquet"):
        raise NotImplementedError(
            f"{p.suffix} is not read by geocv.noise.io; geocv.data provides the real iterator for GEO-Bench-2 datasets."
        )
    raise FileNotFoundError(f"{p} is neither a directory of .npy masks nor a known dataset file")
