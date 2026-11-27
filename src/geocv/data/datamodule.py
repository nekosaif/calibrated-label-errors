"""LightningDataModule for every dataset source: subsets, label replacement, crops, loaders.

Train: random 224 px crops + flips of the tiles in the effective train list (FLAIR-2 1000 list,
A4 25% list), labels replaced from the mask file unless the condition is clean. Val: full 512 px
tiles, both the noisy and the clean label; ``mask`` is the training/stopping target
(``overrides.val_labels``). Test: full clean tiles. Memcrops: the fixed 64-crop train subset (C22).
"""

from __future__ import annotations

import os
import platform
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from geocv.config import ResolvedConfig
from geocv.data.labels import NoisyLabels, Normaliser, fixed_crop, random_crop_flip
from geocv.data.subsets import MemCrop, read_id_list, read_memcrops, read_train_val_split
from geocv.data.tiles import TileSource, make_tiles

try:
    from lightning import LightningDataModule
except ImportError:  # pragma: no cover
    from pytorch_lightning import LightningDataModule  # type: ignore[no-redef]


class TileDataset(Dataset):
    """Items: image (normalised), mask (target), clean, noisy, tile_id, y, x."""

    def __init__(self, tiles: TileSource, indices: Sequence[int], *, normaliser: Normaliser,
                 noisy: NoisyLabels | None, target: str, mode: str, crop_size: int,
                 memcrops: Sequence[MemCrop] | None = None) -> None:
        if target not in ("noisy", "clean"):
            raise ValueError("target must be 'noisy' or 'clean'")
        if mode not in ("train", "eval", "memcrops"):
            raise ValueError("mode must be train | eval | memcrops")
        if mode == "memcrops" and memcrops is None:
            raise ValueError("memcrops mode needs the crop list")
        self.tiles, self.indices, self.norm, self.noisy = tiles, list(indices), normaliser, noisy
        self.target, self.mode, self.crop_size, self.memcrops = target, mode, crop_size, list(memcrops or [])
        self._pos = {t: i for i, t in enumerate(tiles.tile_ids)}

    def __len__(self) -> int:
        return len(self.memcrops) if self.mode == "memcrops" else len(self.indices)

    def _labels(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image, clean, source_noisy = self.tiles[idx]
        tid = self.tiles.tile_ids[idx]
        if source_noisy is not None:
            noisy = source_noisy.long()
        elif self.noisy is not None:
            noisy = torch.from_numpy(self.noisy.get(tid))
        else:
            noisy = clean
        if noisy.shape != clean.shape:
            raise ValueError(f"tile {tid}: noisy mask {tuple(noisy.shape)} vs clean {tuple(clean.shape)}")
        return self.norm(image), clean, noisy

    def __getitem__(self, i: int) -> dict[str, Any]:
        if self.mode == "memcrops":
            c = self.memcrops[i]
            if c.tile_id not in self._pos:
                raise KeyError(f"memcrop tile {c.tile_id!r} is not in the train split")
            idx = self._pos[c.tile_id]
            image, clean, noisy = self._labels(idx)
            image, (clean, noisy) = fixed_crop(image, [clean, noisy], c.y, c.x, self.crop_size)
            y, x = c.y, c.x
        else:
            idx = self.indices[i]
            image, clean, noisy = self._labels(idx)
            y = x = 0
            if self.mode == "train":
                image, (clean, noisy), (y, x) = random_crop_flip(image, [clean, noisy], self.crop_size)
        target = noisy if self.target == "noisy" else clean
        return {"image": image, "mask": target, "clean": clean, "noisy": noisy,
                "tile_id": self.tiles.tile_ids[idx], "y": y, "x": x}


def _is_gb10() -> bool:
    return platform.machine() == "aarch64"


class GeoCVDataModule(LightningDataModule):
    def __init__(self, cfg: ResolvedConfig, *, smoke: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.smoke = smoke or cfg.smoke
        d, m = cfg.data, cfg.model
        self.bands = list(m.bands)
        self.norm = Normaliser(m.normalisation.mean, m.normalisation.std, m.normalisation.divisor)
        self.noisy: NoisyLabels | None = None
        self.train_ids: list[str] = []
        self.val_ids: list[str] = []
        self.num_workers = 0 if self.smoke else int(d.num_workers)
        self.pin_memory = torch.cuda.is_available() and not _is_gb10()
        self._setup_done: set[str] = set()

    # ------------------------------------------------------------------ setup

    def _select(self, tiles: TileSource, ids: Sequence[str] | None, what: str) -> list[int]:
        if ids is None:
            return list(range(len(tiles)))
        pos = {t: i for i, t in enumerate(tiles.tile_ids)}
        missing = [t for t in ids if t not in pos]
        if missing:
            raise KeyError(f"{what}: {len(missing)} listed tile ids are not in the split, e.g. {missing[:3]}")
        return [pos[t] for t in ids]

    def _smoke_limit(self, idx: list[int], n: int) -> list[int]:
        return idx[:n] if self.smoke else idx

    def setup(self, stage: str | None = None) -> None:
        cfg, d = self.cfg, self.cfg.data
        stage = stage or "fit"
        if stage in self._setup_done:
            return
        if stage in ("fit", "validate"):
            train_list: list[str] | None = None
            val_list: list[str] | None = None
            if d.subsets.train_val:
                train_list, val_list = read_train_val_split(d.subsets.train_val)
            if cfg.overrides.train_subset == "realcov":
                # train and validate only on the tiles the real pair covers (Kuro Siwo: CEMS exists for 480 of
                # the 1,250 subset tiles); the clean baseline of that arm uses the same list.
                rc_train, rc_val = read_train_val_split(d.subsets.realcov)
                if train_list is not None and not (set(rc_train) <= set(train_list) and set(rc_val) <= set(val_list or [])):
                    raise ValueError("realcov lists are not subsets of the fixed train/val lists")
                train_list, val_list = rc_train, rc_val
            if cfg.overrides.train_subset == "clean25":
                sub = read_id_list(d.subsets.clean25)
                if train_list is not None and not set(sub) <= set(train_list):
                    raise ValueError("clean25 list is not a subset of the fixed train list")
                train_list = sub
            # FLAIR-2's fixed val list is drawn from the GB-2 *train* split.
            val_split = "train" if d.subsets.train_val else "validation"
            if stage == "fit":
                self.train_tiles = make_tiles(d, "train", self.bands, label_condition=cfg.noise.condition)
                self.train_idx = self._smoke_limit(self._select(self.train_tiles, train_list, "train list"),
                                                   2 * cfg.train.batch_size)
                self.train_ids = [self.train_tiles.tile_ids[i] for i in self.train_idx]
                self.memcrops = read_memcrops(d.subsets.memcrops)
                # Memorisation is measured on *training* tiles only: under the A4 25% subset the crops whose
                # tiles fell outside the subset are dropped (the list itself stays fixed and shipped).
                allowed = set(self.train_tiles.tile_ids) if train_list is None else set(train_list)
                kept = [c for c in self.memcrops if c.tile_id in allowed]
                if not kept:
                    raise KeyError("none of the memcrops tiles is in the effective train list")
                self.n_memcrops_dropped = len(self.memcrops) - len(kept)
                self.memcrops = kept
                if self.smoke:  # pipeline exercise only: 4 corner crops of the first smoke train tiles
                    self.memcrops = [MemCrop(t, 0, 0) for t in self.train_ids[:4]]
            self.val_tiles = make_tiles(d, val_split, self.bands, label_condition=cfg.noise.condition)
            self.val_idx = self._smoke_limit(self._select(self.val_tiles, val_list, "val list"), 2)
            self.val_ids = [self.val_tiles.tile_ids[i] for i in self.val_idx]
            if cfg.noise.mask_path:
                self.noisy = NoisyLabels(cfg.noise.mask_path, expected_shape=(d.tile_size, d.tile_size))
                need = self.val_ids + (self.train_ids if stage == "fit" else [])
                missing = self.noisy.missing(need)
                if missing:
                    raise KeyError(
                        f"mask file {cfg.noise.mask_path} lacks {len(missing)} of the {len(need)} train/val tiles, "
                        f"e.g. {missing[:3]}; the noise generator must cover both splits (C26)"
                    )
            elif cfg.noise.condition not in ("clean", "otsu"):   # real-pair conditions (nlcd, modis, ...) use mask files too
                raise RuntimeError("noisy condition without a resolved mask_path; resolve with require_artefacts=True")
        if stage == "test":
            self.test_tiles = make_tiles(d, "test", self.bands)
            self.test_idx = self._smoke_limit(list(range(len(self.test_tiles))), 2)
        self._setup_done.add(stage)

    # ------------------------------------------------------------------ loaders

    def _loader(self, ds: Dataset, batch_size: int, shuffle: bool, drop_last: bool) -> DataLoader:
        kw: dict[str, Any] = dict(batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                                  num_workers=self.num_workers, pin_memory=self.pin_memory)
        if self.num_workers > 0:
            kw.update(persistent_workers=True, prefetch_factor=2)
        return DataLoader(ds, **kw)

    def train_dataloader(self) -> DataLoader:
        ds = TileDataset(self.train_tiles, self.train_idx, normaliser=self.norm, noisy=self.noisy,
                         target="noisy", mode="train", crop_size=self.cfg.data.crop_size)
        from geocv.train import grad_accumulation

        micro = max(1, self.cfg.train.batch_size // grad_accumulation())   # GEOCV_ACCUMULATE lane option
        return self._loader(ds, micro, shuffle=True, drop_last=len(ds) >= micro)

    def val_dataloader(self) -> DataLoader:
        ds = TileDataset(self.val_tiles, self.val_idx, normaliser=self.norm, noisy=self.noisy,
                         target=self.cfg.train.val_target, mode="eval", crop_size=self.cfg.data.crop_size)
        return self._loader(ds, self.cfg.data.eval_batch_size, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        ds = TileDataset(self.test_tiles, self.test_idx, normaliser=self.norm, noisy=None,
                         target="clean", mode="eval", crop_size=self.cfg.data.crop_size)
        return self._loader(ds, self.cfg.data.eval_batch_size, shuffle=False, drop_last=False)

    def memcrops_dataloader(self) -> DataLoader:
        ds = TileDataset(self.train_tiles, self.train_idx, normaliser=self.norm, noisy=self.noisy,
                         target="noisy", mode="memcrops", crop_size=self.cfg.data.crop_size, memcrops=self.memcrops)
        return self._loader(ds, max(1, self.cfg.data.eval_batch_size), shuffle=False, drop_last=False)

    # ------------------------------------------------------------------ class weights (S2)

    def class_weights(self) -> torch.Tensor | None:
        """Median-frequency weights over the *training* target labels (what a practitioner has), else None."""
        if not self.cfg.train.class_weighted:
            return None
        C, ign = self.cfg.data.num_classes, self.cfg.data.ignore_index
        counts = np.zeros(C, np.int64)
        for idx in self.train_idx:
            _, clean, source_noisy = self.train_tiles[idx]
            tid = self.train_tiles.tile_ids[idx]
            lab = source_noisy if source_noisy is not None else (
                torch.from_numpy(self.noisy.get(tid)) if self.noisy is not None else clean)
            v = lab.reshape(-1)
            v = v[v != ign]
            counts += np.bincount(v.numpy(), minlength=C)[:C]
        freq = counts / max(1, counts.sum())
        present = freq > 0
        w = np.zeros(C, np.float64)
        w[present] = np.median(freq[present]) / freq[present]
        return torch.tensor(w, dtype=torch.float32)
