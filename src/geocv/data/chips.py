"""Chip-array tile source shared by the extension datasets (D1..D7 of the 2026-11-08 extension plan).

Every dataset that has no GEO-Bench-2 tortilla (Chesapeake, SEN12MS/DFC2020, EnviroAtlas, OpenEarthMap, and the
real-noise layers of the GEO-Bench-2 ones) is converted ONCE on the master by its ``python -I -m geocv.data.<name>
build`` command into one fixed layout under ``$GEOCV_DATA/<dataset>/``::

    <split>_image.npy      uint8 / uint16 / float32 [N, C, H, W]   raw sensor values, band order of chips.json
    <split>_clean.npy      uint8 [N, H, W]                          reference label (the clean mask)
    <split>_<real>.npy     uint8 [N, H, W]                          the real weak label layer (pair datasets only)
    <split>_ids.txt        one tile id per line, unique, same order as the arrays
    chips.json             provenance: source, citation, bands, classes, ignore value, class maps, per-split counts

with ``split`` in ``train | validation | test``. Workers never build: they rsync the arrays from the master
and the manifest records every file.

``ChipArrayTiles`` serves the ``geocv.data.tiles.TileSource`` protocol over that layout: raw image tensor, clean
mask, and the real weak mask as the third element when ``source_kwargs["label_condition"]`` names it (train and
validation only, test always scores the reference label). It is the only loader code the harness needs at train
time, so every extension dataset trains through one tested path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SPLIT_FILES = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}


def write_chips(out: Path, split: str, image: np.ndarray, clean: np.ndarray, ids: Sequence[str],
                real: dict[str, np.ndarray] | None = None) -> None:
    """Write one split of the chip-array layout (arrays must agree on N; ids unique)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    split = SPLIT_FILES[split]
    if image.ndim != 4 or clean.ndim != 3 or image.shape[0] != clean.shape[0] or image.shape[-2:] != clean.shape[-2:]:
        raise ValueError(f"{split}: image {image.shape} and clean {clean.shape} disagree")
    if len(ids) != image.shape[0] or len(set(ids)) != len(ids):
        raise ValueError(f"{split}: {len(ids)} ids for {image.shape[0]} chips (unique required)")
    np.save(out / f"{split}_image.npy", image)
    np.save(out / f"{split}_clean.npy", clean.astype(np.uint8))
    for name, arr in (real or {}).items():
        if arr.shape != clean.shape:
            raise ValueError(f"{split}: real layer {name} {arr.shape} vs clean {clean.shape}")
        np.save(out / f"{split}_{name}.npy", arr.astype(np.uint8))
    (out / f"{split}_ids.txt").write_text("".join(f"{t}\n" for t in ids))


def write_meta(out: Path, meta: dict[str, Any]) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "chips.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")


def read_meta(root: Path) -> dict[str, Any]:
    p = Path(root) / "chips.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: build the chips once on the master (geocv.data.<dataset> build)")
    return json.loads(p.read_text())


class ChipArrayTiles:
    """``TileSource`` over the chip-array layout (see module docstring)."""

    def __init__(self, dataset: str, root: str | Path, split: str, bands: Sequence[str], source_kwargs: dict,
                 ignore_index: int, *, all_bands: Sequence[str], real_conditions: Sequence[str] = ()) -> None:
        import torch  # noqa: F401  (TileSource items are tensors)

        self.dataset = dataset
        self.split = SPLIT_FILES[split]
        cond = str(dict(source_kwargs or {}).get("label_condition", "clean"))
        if cond != "clean" and cond not in real_conditions:
            raise ValueError(f"{dataset}: label_condition must be 'clean' or one of {tuple(real_conditions)}, got {cond!r}")
        self.label_condition = "clean" if self.split == "test" else cond
        root = Path(root)
        need = [root / f"{self.split}_{k}" for k in ("image.npy", "clean.npy", "ids.txt")]
        if self.label_condition != "clean":
            need.append(root / f"{self.split}_{self.label_condition}.npy")
        missing = [str(p) for p in need if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{dataset} chips missing: {missing}. copy ~/data/geocv/{dataset}/ from the machine that built it; the master builds once with `python -I -m geocv.data.{dataset} build`."
            )
        self.image = np.load(need[0], mmap_mode="r")
        self.clean = np.load(need[1], mmap_mode="r")
        self.tile_ids = need[2].read_text().split()
        self.weak = np.load(need[3], mmap_mode="r") if self.label_condition != "clean" else None
        n = self.image.shape[0]
        if len(self.tile_ids) != n or len(set(self.tile_ids)) != len(self.tile_ids):
            raise ValueError(f"{need[2]}: {len(self.tile_ids)} ids (unique required) for {n} chips")
        if self.clean.shape[0] != n or (self.weak is not None and self.weak.shape[0] != n):
            raise ValueError(f"{dataset}/{self.split}: array lengths differ")
        all_bands = [str(b) for b in all_bands]
        if self.image.shape[1] != len(all_bands):
            raise ValueError(f"{dataset}: image has {self.image.shape[1]} bands, chips.json / YAML list {len(all_bands)}")
        unknown = [b for b in bands if b not in all_bands]
        if unknown:
            raise ValueError(f"{dataset}: bands {unknown} not in {all_bands}")
        self.bands = [str(b) for b in bands]
        self.band_idx = [all_bands.index(b) for b in self.bands]
        self.ignore_index = int(ignore_index)
        meta = read_meta(root)
        self.file_ignore = int(meta.get("ignore", 255))

    def __len__(self) -> int:
        return len(self.tile_ids)

    def _label(self, arr: np.ndarray, idx: int):
        import torch

        m = np.asarray(arr[idx]).astype(np.int64)
        if self.file_ignore != self.ignore_index:
            m[m == self.file_ignore] = self.ignore_index
        return torch.from_numpy(m)

    def __getitem__(self, idx: int):
        import torch

        img = torch.from_numpy(np.ascontiguousarray(np.asarray(self.image[idx])[self.band_idx]).astype(np.float32))
        noisy = self._label(self.weak, idx) if self.weak is not None else None
        return img, self._label(self.clean, idx), noisy


def band_stats(root: Path, split: str = "train") -> dict[str, dict[str, float]]:
    """Per-band mean / std of a split in raw units (for the dataset YAML ``dataset_stats``)."""
    meta = read_meta(root)
    img = np.load(Path(root) / f"{SPLIT_FILES[split]}_image.npy", mmap_mode="r")
    x = np.asarray(img, dtype=np.float64)
    mean, std = x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3))
    bands = meta["bands"]
    return {"mean": {b: float(v) for b, v in zip(bands, mean)}, "std": {b: float(v) for b, v in zip(bands, std)}}


def draw_windows(n_rows: int, n_cols: int, chip: int, rng: np.random.Generator, n: int | None = None) -> list[tuple[int, int]]:
    """Non-overlapping ``chip`` windows of an ``n_rows x n_cols`` raster in a seeded random order (at most ``n``)."""
    wins = [(y, x) for y in range(0, n_rows - chip + 1, chip) for x in range(0, n_cols - chip + 1, chip)]
    order = rng.permutation(len(wins))
    out = [wins[i] for i in order]
    return out if n is None else out[:n]
