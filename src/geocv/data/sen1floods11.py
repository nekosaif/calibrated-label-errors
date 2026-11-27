"""Sen1Floods11 with real weak labels (C20): the Otsu-thresholded S1 labels replace the hand labels.

``Sen1Floods11Otsu`` subclasses TerraTorch's ``Sen1Floods11NonGeo``:
with ``label_condition="otsu"`` the label folder and glob become ``S1OtsuLabelHand`` /
``*_S1OtsuLabelHand.tif`` while the hand labels stay reachable through ``clean_mask``. The split
files ``flood_{train,valid,test}_data.txt`` live under a configurable ``split_dir``.
``Sen1Floods11OtsuDataModule`` is the matching ``Sen1Floods11NonGeoDataModule`` subclass;
``Sen1Floods11Tiles`` adapts the dataset to ``geocv.data.tiles.TileSource``.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from terratorch.datamodules.sen1floods11 import Sen1Floods11NonGeoDataModule
from terratorch.datasets import Sen1Floods11NonGeo
from terratorch.datasets.utils import filter_valid_files

OTSU_LABEL_DIR = "v1.1/data/flood_events/HandLabeled/S1OtsuLabelHand"
OTSU_LABEL_SUFFIX = "_S1OtsuLabelHand.tif"
HAND_LABEL_SUFFIX = "_LabelHand.tif"
LABEL_CONDITIONS = ("clean", "otsu")


class Sen1Floods11Otsu(Sen1Floods11NonGeo):
    def __init__(self, data_root: str, split: str = "train", bands: Sequence[str] = Sen1Floods11NonGeo.BAND_SETS["all"],
                 transform=None, constant_scale: float = 0.0001, no_data_replace: float | None = 0,
                 no_label_replace: int | None = -1, use_metadata: bool = False, *, label_condition: str = "clean",
                 split_dir: str | None = None, otsu_label_dir: str = OTSU_LABEL_DIR,
                 otsu_label_suffix: str = OTSU_LABEL_SUFFIX, otsu_nodata_value: int | None = -1) -> None:
        if label_condition not in LABEL_CONDITIONS:
            raise ValueError(f"label_condition must be one of {LABEL_CONDITIONS}, got {label_condition!r}")
        if split_dir is not None:
            self.split_dir = split_dir  # instance attribute shadows the class attribute used by the parent
        super().__init__(data_root=data_root, split=split, bands=bands, transform=transform,
                         constant_scale=constant_scale, no_data_replace=no_data_replace,
                         no_label_replace=no_label_replace, use_metadata=use_metadata)
        self.label_condition = label_condition
        self.hand_mask_files = list(self.segmentation_mask_files)
        self.otsu_nodata_value = otsu_nodata_value
        if label_condition == "otsu":
            split_file = Path(data_root) / self.split_dir / f"flood_{self.splits[split]}_data.txt"
            with open(split_file) as f:
                valid = {line.strip() for line in f if line.strip()}
            otsu_dir = Path(data_root) / otsu_label_dir
            files = sorted(glob.glob(os.path.join(otsu_dir, f"*{otsu_label_suffix}")))
            files = filter_valid_files(files, valid_files=valid, ignore_extensions=True, allow_substring=True)
            if len(files) != len(self.image_files):
                raise FileNotFoundError(
                    f"{otsu_dir}: {len(files)} Otsu labels for {len(self.image_files)} {split} images "
                    f"(suffix {otsu_label_suffix!r}); convert the GCS split csv and check the folder (C20)"
                )
            for img, lab in zip(self.image_files, files):
                if _location(img) != _location(lab):
                    raise ValueError(f"Otsu label {lab} does not match image {img}")
            self.segmentation_mask_files = files

    @property
    def tile_ids(self) -> list[str]:
        return [_location(f) for f in self.image_files]

    def _read_mask(self, path: str) -> torch.Tensor:
        arr = self._load_file(path, nan_replace=self.no_label_replace).to_numpy()[0]
        return torch.from_numpy(np.asarray(arr)).long()

    def clean_mask(self, index: int) -> torch.Tensor:
        """Hand label of ``index`` regardless of ``label_condition``."""
        return self._read_mask(self.hand_mask_files[index])

    def __getitem__(self, index: int) -> dict[str, Any]:
        out = super().__getitem__(index)
        if self.label_condition == "otsu" and self.otsu_nodata_value is not None and self.no_label_replace is not None \
                and self.otsu_nodata_value != self.no_label_replace:
            m = out["mask"]
            m[m == self.otsu_nodata_value] = self.no_label_replace
            out["mask"] = m
        return out


def _location(path: str) -> str:
    """``Bolivia_103757`` from ``.../Bolivia_103757_S2Hand.tif`` (first two underscore fields)."""
    return "_".join(os.path.basename(path).split("_")[:2])


def convert_gcs_splits(csv_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """GCS ``flood_{train,valid,test}_data.csv`` (rows ``<loc>_S1Hand.tif,<loc>_LabelHand.tif``) -> TerraTorch
    ``flood_{split}_data.txt`` with one location id per line (the substring TerraTorch matches file names on)."""
    csv_dir, out_dir = Path(csv_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for split in ("train", "valid", "test"):
        src = csv_dir / f"flood_{split}_data.csv"
        if not src.is_file():
            raise FileNotFoundError(f"{src} missing (download the v1.1 splits from GCS, not the HF mirror; C20)")
        locs: list[str] = []
        for line in src.read_text().splitlines():
            first = line.strip().split(",")[0]
            if first and not first.lower().startswith("s1"):
                locs.append(_location(first))
        if not locs:
            raise ValueError(f"{src} holds no rows")
        dst = out_dir / f"flood_{split}_data.txt"
        dst.write_text("".join(f"{l}\n" for l in locs))
        written.append(dst)
    return written


class Sen1Floods11OtsuDataModule(Sen1Floods11NonGeoDataModule):
    """TerraTorch datamodule with ``label_condition`` ('clean' | 'otsu') and a configurable split dir."""

    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 0,
                 bands: Sequence[str] = Sen1Floods11NonGeo.all_band_names, *, label_condition: str = "clean",
                 split_dir: str | None = None, otsu_label_dir: str = OTSU_LABEL_DIR,
                 otsu_label_suffix: str = OTSU_LABEL_SUFFIX, otsu_nodata_value: int | None = -1, **kwargs: Any) -> None:
        super().__init__(data_root=data_root, batch_size=batch_size, num_workers=num_workers, bands=bands, **kwargs)
        self.dataset_class = Sen1Floods11Otsu
        self.label_condition = label_condition
        self.otsu_kwargs = dict(split_dir=split_dir, otsu_label_dir=otsu_label_dir,
                                otsu_label_suffix=otsu_label_suffix, otsu_nodata_value=otsu_nodata_value)

    def _make(self, split: str, transform) -> Sen1Floods11Otsu:
        # test labels stay the hand labels (reference labels are never weak)
        cond = self.label_condition if split in ("train", "val") else "clean"
        return Sen1Floods11Otsu(split=split, data_root=self.data_root, transform=transform, bands=self.bands,
                                constant_scale=self.constant_scale, no_data_replace=self.no_data_replace,
                                no_label_replace=self.no_label_replace, use_metadata=self.use_metadata,
                                label_condition=cond, **self.otsu_kwargs)

    def setup(self, stage: str) -> None:
        if stage in ["fit"]:
            self.train_dataset = self._make("train", self.train_transform)
        if stage in ["fit", "validate"]:
            self.val_dataset = self._make("val", self.val_transform)
        if stage in ["test"]:
            self.test_dataset = self._make("test", self.test_transform)
        if stage in ["predict"]:
            self.predict_dataset = self._make("test", self.predict_transform)


class Sen1Floods11Tiles:
    """``TileSource`` over ``Sen1Floods11Otsu``: raw scaled reflectance, hand label, Otsu label (or None)."""

    def __init__(self, root: str | Path, split: str, bands: Sequence[str], source_kwargs: dict, ignore_index: int) -> None:
        split = {"validation": "val"}.get(split, split)
        kw = dict(source_kwargs)
        cond = str(kw.pop("label_condition", "clean"))
        if split == "test":
            cond = "clean"
        self.ds = Sen1Floods11Otsu(
            data_root=str(root), split=split, bands=list(bands), transform=None, no_label_replace=ignore_index,
            label_condition=cond, split_dir=kw.get("split_dir"), otsu_label_dir=kw.get("otsu_label_dir", OTSU_LABEL_DIR),
            otsu_label_suffix=kw.get("otsu_label_suffix", OTSU_LABEL_SUFFIX),
            otsu_nodata_value=kw.get("otsu_nodata_value", -1),
        )
        self.bands = [str(b) for b in bands]
        self.tile_ids = self.ds.tile_ids
        if len(set(self.tile_ids)) != len(self.tile_ids):
            raise ValueError("Sen1Floods11 locations are not unique within the split")

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        s = self.ds[idx]
        image = s["image"].float()
        if self.ds.label_condition == "otsu":
            return image, self.ds.clean_mask(idx), s["mask"].long()
        return image, s["mask"].long(), None
