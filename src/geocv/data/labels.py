"""Label replacement from a packed mask file, per-band normalisation and the train crop/flip."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch

from geocv.noise.pack import PackedMasks


class NoisyLabels:
    """``tile_id -> corrupted mask`` from one ``<mask>.npz`` written by ``geocv.noise.pack``.

    The file is opened lazily in every DataLoader worker (an ``NpzFile`` holds a file handle
    that must not cross a fork).
    """

    def __init__(self, path: str | os.PathLike, *, expected_shape: tuple[int, int] | None = None) -> None:
        self.path = str(path)
        self.expected_shape = expected_shape
        self._pm: PackedMasks | None = None
        self._pid: int | None = None
        pm = PackedMasks.open(self.path)
        self.header = dict(pm.header)
        self.tile_ids = set(pm.tile_ids)
        pm.close()

    @property
    def payload_sha(self) -> str:
        return str(self.header["mask_sha"])

    def _packed(self) -> PackedMasks:
        if self._pm is None or self._pid != os.getpid():
            self._pm = PackedMasks.open(self.path)
            self._pid = os.getpid()
        return self._pm

    def has(self, tile_id: str) -> bool:
        return tile_id in self.tile_ids

    def get(self, tile_id: str) -> np.ndarray:
        if tile_id not in self.tile_ids:
            raise KeyError(
                f"tile {tile_id!r} has no entry in mask file {self.path} (dataset {self.header.get('dataset')}, "
                f"{self.header.get('noise_type')} {self.header.get('level')}); the mask set must cover every "
                "train and val tile of the run"
            )
        m = self._packed().get(tile_id).astype(np.int64)
        if self.expected_shape is not None and tuple(m.shape) != tuple(self.expected_shape):
            raise ValueError(f"mask {tile_id} has shape {m.shape}, tile is {self.expected_shape}")
        return m

    def missing(self, tile_ids: Sequence[str]) -> list[str]:
        return [t for t in tile_ids if t not in self.tile_ids]


class Normaliser:
    """``(x / divisor - mean) / std`` per channel, from the resolved ``NormalisationSpec``."""

    def __init__(self, mean: Sequence[float], std: Sequence[float], divisor: Sequence[float] | None = None) -> None:
        c = len(mean)
        if len(std) != c or (divisor is not None and len(divisor) != c):
            raise ValueError("mean, std and divisor must have one value per band")
        self.mean = torch.tensor(mean, dtype=torch.float32).view(c, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(c, 1, 1)
        self.div = torch.tensor(divisor if divisor is not None else [1.0] * c, dtype=torch.float32).view(c, 1, 1)
        if torch.any(self.std <= 0) or torch.any(self.div <= 0):
            raise ValueError("std and divisor must be positive")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] != self.mean.shape[0]:
            raise ValueError(f"image has {x.shape[0]} channels, normaliser expects {self.mean.shape[0]}")
        return (x / self.div - self.mean) / self.std


def random_crop_flip(image: torch.Tensor, masks: Sequence[torch.Tensor], crop: int,
                     gen: torch.Generator | None = None) -> tuple[torch.Tensor, list[torch.Tensor], tuple[int, int]]:
    """Random ``crop x crop`` window plus independent horizontal / vertical flips, applied to all inputs."""
    h, w = image.shape[-2:]
    if crop > h or crop > w:
        raise ValueError(f"crop {crop} larger than tile {h}x{w}")
    y = int(torch.randint(0, h - crop + 1, (1,), generator=gen)) if h > crop else 0
    x = int(torch.randint(0, w - crop + 1, (1,), generator=gen)) if w > crop else 0
    flips = torch.rand(2, generator=gen)
    img = image[..., y:y + crop, x:x + crop]
    out = [m[..., y:y + crop, x:x + crop] for m in masks]
    if flips[0] < 0.5:
        img, out = img.flip(-1), [m.flip(-1) for m in out]
    if flips[1] < 0.5:
        img, out = img.flip(-2), [m.flip(-2) for m in out]
    return img.contiguous(), [m.contiguous() for m in out], (y, x)


def fixed_crop(image: torch.Tensor, masks: Sequence[torch.Tensor], y: int, x: int, crop: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    h, w = image.shape[-2:]
    if y < 0 or x < 0 or y + crop > h or x + crop > w:
        raise ValueError(f"crop ({y}, {x}, {crop}) outside the {h}x{w} tile")
    return image[..., y:y + crop, x:x + crop].contiguous(), [m[..., y:y + crop, x:x + crop].contiguous() for m in masks]
