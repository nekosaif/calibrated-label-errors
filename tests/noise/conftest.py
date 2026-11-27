"""Synthetic masks for the noise tests: binary blobs (burn_scars-like) and 13-class Voronoi maps (FLAIR-like)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytest.importorskip("scipy")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from noise_testlib import BURN_IGNORE, FLAIR_CLASSES, FLAIR_IGNORE  # noqa: E402


def blob_mask(rng: np.random.Generator, h: int = 96, w: int = 96, n_blobs: int = 6, ignore: int = BURN_IGNORE) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    for _ in range(n_blobs):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        r = rng.integers(4, 16)
        m[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 1
    if rng.random() < 0.7:  # no-data stripe and a no-data patch, like HLS tiles
        m[:, : rng.integers(1, 12)] = ignore
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        m[max(0, cy - 6) : cy + 6, max(0, cx - 6) : cx + 6] = ignore
    return m


def voronoi_mask(rng: np.random.Generator, h: int = 96, w: int = 96, n_seeds: int = 30, ignore: int = FLAIR_IGNORE) -> np.ndarray:
    pts = rng.integers(0, [h, w], size=(n_seeds, 2))
    lab = rng.integers(0, FLAIR_CLASSES, size=n_seeds)
    yy, xx = np.mgrid[:h, :w]
    d = (yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2
    m = lab[np.argmin(d, -1)].astype(np.uint8)
    if rng.random() < 0.5:
        m[-rng.integers(1, 8) :, :] = ignore
    return m


@pytest.fixture(scope="session")
def binary_tiles() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1234)
    return {f"burn_{i:03d}": blob_mask(rng) for i in range(24)}


@pytest.fixture(scope="session")
def multiclass_tiles() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(4321)
    return {f"flair_{i:03d}": voronoi_mask(rng) for i in range(16)}
