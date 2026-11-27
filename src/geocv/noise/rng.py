"""Deterministic per-tile random streams.

Every corruption of one tile draws from a Generator seeded from
``(noise_seed, tile_id, noise_type)`` through sha256, so the stream does not
depend on the order in which tiles are processed, on the number of worker
processes, or on the knob value.
"""

from __future__ import annotations

import hashlib

import numpy as np

NoiseType = str
NOISE_TYPES: tuple[NoiseType, ...] = ("shift", "coarse", "boundary", "omission")
# Operator variants of the later block N18: one-sided versions of the two zero-mean
# operators. They are separate types with their own stream salt, so nothing about the four types above changes
# (same draws, same masks, same mask_sha). variant -> the type it is a one-sided version of.
VARIANT_OF: dict[NoiseType, NoiseType] = {"shift_fixed": "shift", "boundary_dilate": "boundary"}
VARIANT_TYPES: tuple[NoiseType, ...] = tuple(VARIANT_OF)
ALL_TYPES: tuple[NoiseType, ...] = NOISE_TYPES + VARIANT_TYPES


def derive_seed(noise_seed: int, tile_id: str, *salt: str) -> int:
    """Return a 128-bit integer seed derived from the canonical key."""
    key = "\x1f".join(["geocv.noise", str(int(noise_seed)), str(tile_id), *salt])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big")


def tile_rng(noise_seed: int, tile_id: str, noise_type: NoiseType) -> np.random.Generator:
    if noise_type not in ALL_TYPES:
        raise ValueError(f"unknown noise type {noise_type!r}; expected one of {ALL_TYPES}")
    return np.random.Generator(np.random.PCG64(derive_seed(noise_seed, tile_id, noise_type)))


def realise_knob(knob: float, u: float) -> int:
    """Integer knob for one tile: ``floor(knob) + Bernoulli(frac(knob))``.

    ``u`` is a uniform draw made once per tile, independent of the knob, so
    the realised integer is monotone in the real-valued knob.
    """
    if knob < 0:
        raise ValueError(f"knob must be non-negative, got {knob}")
    base = int(np.floor(knob))
    frac = knob - base
    return base + (1 if u < frac else 0)


def fixed_direction(noise_seed: int) -> float:
    """The one offset direction (radians) of a ``shift_fixed`` realisation: a function of ``noise_seed`` only, so every
    tile of the realisation is displaced the same way (a systematic registration offset), and realisations differ."""
    rng = np.random.Generator(np.random.PCG64(derive_seed(noise_seed, "", "shift_fixed", "direction")))
    return float(rng.uniform(0.0, 2.0 * np.pi))
