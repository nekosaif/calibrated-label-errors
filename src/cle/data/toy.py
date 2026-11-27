"""Synthetic tiles for CPU tests: deterministic in (split, index), learnable in a few steps.

Image channel 0 carries a smooth blob field whose threshold defines class 1 (blob) and a thin
ring around it class 2; the other channels are noise. A 2 px border is ``ignore_index`` so the
ignore path is exercised everywhere. Values are in [0, 1].
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

SPLIT_OFFSETS = {"train": 0, "val": 100_000, "validation": 100_000, "test": 200_000}


class ToyTiles:
    bands_all = ["c0", "c1", "c2", "c3"]

    def __init__(self, split: str, bands: Sequence[str], source_kwargs: dict, *, tile_size: int,
                 num_classes: int, ignore_index: int) -> None:
        key = {"validation": "val"}.get(split, split)
        n = int(source_kwargs.get(f"n_{key}", 8))
        self.split, self.n, self.tile_size = key, n, int(tile_size)
        self.bands = [str(b) for b in bands]
        unknown = set(self.bands) - set(self.bands_all)
        if unknown:
            raise ValueError(f"toy bands {sorted(unknown)} unknown; have {self.bands_all}")
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.tile_ids = [f"toy_{key}_{i:04d}" for i in range(n)]

    def __len__(self) -> int:
        return self.n

    def _arrays(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(SPLIT_OFFSETS[self.split] + idx)
        t = self.tile_size
        yy, xx = np.mgrid[0:t, 0:t].astype(np.float32) / t
        field = np.zeros((t, t), np.float32)
        for _ in range(3):
            cy, cx, r = rng.uniform(0.2, 0.8, 3) * np.array([1, 1, 0.35], np.float32)
            field += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (r + 0.05) ** 2))
        field = field / field.max()
        mask = np.zeros((t, t), np.int64)
        mask[field > 0.55] = 1
        ring = (field > 0.35) & (field <= 0.55)
        mask[ring] = 2 if self.num_classes > 2 else 0
        mask[:2, :], mask[-2:, :], mask[:, :2], mask[:, -2:] = (self.ignore_index,) * 4
        chans = {
            "c0": field,
            "c1": np.clip(field + rng.normal(0, 0.1, (t, t)), 0, 1).astype(np.float32),
            "c2": rng.uniform(0, 1, (t, t)).astype(np.float32),
            "c3": (1 - field).astype(np.float32),
        }
        image = np.stack([chans[b] for b in self.bands], 0)
        return image, mask

    def __getitem__(self, idx: int):
        import torch

        image, mask = self._arrays(idx)
        return torch.from_numpy(image).float(), torch.from_numpy(mask).long(), None
