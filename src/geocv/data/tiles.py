"""Tile sources: one 512 px image + clean label per tile id, raw (un-normalised) values.

``GeoBenchTiles`` reads the GEO-Bench-2 tortilla datasets through ``geobench_v2.datasets``
(``GeoBenchBurnScars`` / ``GeoBenchFLAIR2``, constructor per ds_burn_scars.py / ds_flair2.py)
with an identity normaliser and no transforms, so normalisation is done once, by
``geocv.data.labels.Normaliser``, from the values recorded in ``config_resolved.yaml``.
The tile id is the tortilla sample id (``tortilla:id``); noise masks are keyed by it.
``iter_clean_masks`` is the mask iterator the noise generator (``geocv.noise``) consumes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

import numpy as np

SPLIT_ALIASES = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}


class TileSource(Protocol):
    tile_ids: list[str]
    bands: list[str]

    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[Any, Any, Any]:
        """(image float32 [C, H, W] in raw units, clean mask int64 [H, W], source-noisy mask or None).

        The third element is only non-None for sources whose weak labels come from the data
        itself (Sen1Floods11 Otsu, C20); simulated noise is applied from mask files instead.
        """
        ...


GB2_CLASSES = {"burn_scars": "GeoBenchBurnScars", "flair2": "GeoBenchFLAIR2",
               # extension datasets D2 / D5 / D6
               "cloudsen12": "GeoBenchCloudSen12", "spacenet2": "GeoBenchSpaceNet2", "kuro_siwo": "GeoBenchKuroSiwo"}
# Label remaps of the extension tortillas onto the harness's class sets (geocv.noise.calibrate DATASET_PRESETS):
# value in the GB-2 mask -> our class, anything else (the tortilla's own no-data entry) -> ignore (255).
# SpaceNet 2: GB-2 adds 1 to {background, building} and reserves 0 ("background" entry) for no-data -> 1 -> 0, 2 -> 1.
# Kuro Siwo: GB-2 CLASS_MAPPING gives 0 No Data, 1 No Water, 2 Permanent Water, 3 Flood -> 1 -> 0, 2 -> 1, 3 -> 2.
# CloudSEN12: the four classes as shipped (clear, thick, thin, shadow). VERIFY on data.
GB2_LABEL_REMAP: dict[str, dict[int, int] | None] = {"burn_scars": None, "flair2": None, "cloudsen12": None,
                                                     "spacenet2": {1: 0, 2: 1}, "kuro_siwo": {1: 0, 2: 1, 3: 2}}
GB2_IGNORE = 255


class GeoBenchTiles:
    """GEO-Bench-2 tiles (burn_scars, flair2, cloudsen12, spacenet2, kuro_siwo) with raw values and tortilla ids.

    ``tile_size`` (extension datasets) fits every sample to one fixed square: a larger sample is centre-cropped and a
    smaller one is padded (image reflect, mask ignore), so the packed noise masks and the tiled inference see one shape.
    """

    def __init__(self, name: str, root: str | Path, split: str, bands: Sequence[str], *,
                 tile_size: int | None = None, ignore_index: int = GB2_IGNORE) -> None:
        if name not in GB2_CLASSES:
            raise ValueError(f"GeoBenchTiles supports {sorted(GB2_CLASSES)}, not {name!r}")
        import torch.nn as nn
        from geobench_v2 import datasets as gb2

        cls = getattr(gb2, GB2_CLASSES[name])
        root = Path(root)
        missing = [p for p in cls.paths if not (root / p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{name}: {missing} not under {root}. copy ~/data/geocv/{name}/ from the machine that built it; "
                "the harness never downloads datasets."
            )
        self.name, self.split, self.bands = name, SPLIT_ALIASES[split], [str(b) for b in bands]
        self.tile_size, self.ignore_index = tile_size, int(ignore_index)
        self.remap = GB2_LABEL_REMAP.get(name)
        # band_order as a flat list -> one stacked "image" tensor also for the multi-modal FLAIR-2
        # (data_util.rearrange_bands, list case); nn.Identity -> raw values, no z-score.
        if name == "kuro_siwo":
            # geobenchv2 0.9 GeoBenchKuroSiwo differs from the other GB-2 classes (before any D6 run): no
            # `metadata` argument, band_order is a {modality: bands} dict and the sample holds one tensor per time step.
            # D6 uses the post-event SAR (VV, VH) plus the DEM; __getitem__ picks the requested bands by name.
            unknown = sorted(set(self.bands) - {"vv", "vh", "dem"})
            if unknown:
                raise ValueError(f"kuro_siwo: unknown bands {unknown} (vv, vh, dem)")
            order: dict[str, list[str]] = {"sar": ["vv", "vh"]}
            if "dem" in self.bands:
                order["dem"] = ["dem"]
            self.ds = cls(root=str(root), split=self.split, band_order=order, data_normalizer=nn.Identity,
                          transforms=None, return_stacked_image=False, time_step=["post"], download=False)
        else:
            self.ds = cls(root=str(root), split=self.split, band_order=self.bands, data_normalizer=nn.Identity,
                          transforms=None, metadata=None, download=False)
        df = self.ds.data_df
        if "tortilla:id" in df.columns:
            ids = [str(t) for t in df["tortilla:id"].tolist()]
        else:  # pragma: no cover - older tortilla layouts
            ids = [f"{name}_{self.split}_{i:06d}" for i in range(len(df))]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}/{self.split}: tortilla ids are not unique; cannot key noise masks by tile")
        self.tile_ids = ids

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        s = self.ds[idx]
        if self.name == "kuro_siwo":
            image = _kuro_siwo_image(s, self.bands)
        else:
            image = s["image"] if "image" in s else _stack_modalities(s, self.bands)
        mask = s["mask"].long()
        if self.remap is not None:
            mask = remap_labels(mask, self.remap, self.ignore_index)
        image, mask = image.float(), mask
        if self.tile_size is not None:
            image, mask = fit_tile(image, mask, self.tile_size, self.ignore_index)
        return image, mask, None


def remap_labels(mask, remap: dict[int, int], ignore_index: int):
    """Map label values through ``remap``; values not in it become ``ignore_index``."""
    import torch

    out = torch.full_like(mask, int(ignore_index))
    for src, dst in remap.items():
        out[mask == int(src)] = int(dst)
    return out


def fit_tile(image, mask, size: int, ignore_index: int):
    """Centre-crop (larger) or pad (smaller: image reflect, mask ignore) to ``size x size``."""
    import torch
    import torch.nn.functional as F

    h, w = mask.shape[-2:]
    if h > size or w > size:
        y0, x0 = max(0, (h - size) // 2), max(0, (w - size) // 2)
        image = image[..., y0:y0 + min(h, size), x0:x0 + min(w, size)]
        mask = mask[..., y0:y0 + min(h, size), x0:x0 + min(w, size)]
        h, w = mask.shape[-2:]
    if h < size or w < size:
        pad = (0, size - w, 0, size - h)
        image = F.pad(image[None], pad, mode="reflect")[0] if min(h, w) > 1 else F.pad(image, pad)
        mask = F.pad(mask, pad, value=int(ignore_index))
    return image, mask


def _kuro_siwo_image(sample: dict, bands: Sequence[str]):
    """Kuro Siwo: the post-event SAR (``image_post``, VV then VH) and the DEM (``image_dem``) picked band by band, so
    a repeat such as [vv, vh, vv] (the SAR false colour of the RGB encoders) is allowed."""
    import torch

    post = sample["image_post"]
    if post.ndim == 4:          # [C, T, H, W] with one time step
        post = post[:, 0]
    src = {"vv": post[0], "vh": post[1]}
    if "image_dem" in sample:
        dem = sample["image_dem"]
        src["dem"] = dem.reshape(-1, *dem.shape[-2:])[0]
    missing = [b for b in bands if b not in src]
    if missing:
        raise KeyError(f"kuro_siwo sample lacks bands {missing} (has {sorted(src)})")
    return torch.stack([src[b] for b in bands], dim=0)


def _stack_modalities(sample: dict, bands: Sequence[str]):
    """Fallback for a dict-of-modalities sample: concatenate ``image_<mod>`` tensors in band order."""
    import torch

    parts = [v for k, v in sample.items() if k.startswith("image_")]
    if not parts:
        raise KeyError(f"sample has no image tensors (keys {sorted(sample)})")
    x = torch.cat(parts, dim=0)
    if x.shape[0] != len(bands):
        raise ValueError(f"stacked modalities give {x.shape[0]} channels, bands list has {len(bands)}")
    return x


def make_tiles(data_cfg: Any, split: str, bands: Sequence[str], *, label_condition: str = "clean") -> TileSource:
    """Tile source for a resolved ``DataConfig`` (source geobench_v2 | sen1floods11 | toy).

    ``label_condition`` only matters for sources with their own weak labels (sen1floods11 'otsu').
    """
    if data_cfg.source == "geobench_v2":
        if data_cfg.name in ("burn_scars", "flair2"):   # byte-stable path of the main grid: no fitting, no remap
            return GeoBenchTiles(data_cfg.name, data_cfg.root, split, bands)
        return GeoBenchTiles(data_cfg.name, data_cfg.root, split, bands, tile_size=data_cfg.tile_size,
                             ignore_index=data_cfg.ignore_index)
    if data_cfg.source == "chips":
        # Extension datasets built once on the master into the chip-array layout (geocv.data.chips): chesapeake (D1),
        # dfc2020 (D3), enviroatlas (D4), openearthmap (D7). Real weak layers are read by geocv.noise.real_pairs at
        # build time and reach training as packed mask files, so the harness always reads the clean label here.
        from geocv.data.chips import ChipArrayTiles

        kw = dict(data_cfg.source_kwargs)
        all_bands = kw.pop("all_bands", None) or _yaml_all_bands(data_cfg.name)
        return ChipArrayTiles(data_cfg.name, data_cfg.root, split, bands, kw, data_cfg.ignore_index,
                              all_bands=all_bands, real_conditions=tuple(kw.pop("real_conditions", ()) or ()))
    if data_cfg.source == "sen1floods11":
        from geocv.data.sen1floods11 import Sen1Floods11Tiles

        kw = dict(data_cfg.source_kwargs)
        kw["label_condition"] = label_condition if label_condition == "otsu" else "clean"
        return Sen1Floods11Tiles(data_cfg.root, split, bands, kw, data_cfg.ignore_index)
    if data_cfg.source == "toy":
        from geocv.data.toy import ToyTiles

        return ToyTiles(split, bands, data_cfg.source_kwargs, tile_size=data_cfg.tile_size,
                        num_classes=data_cfg.num_classes, ignore_index=data_cfg.ignore_index)
    raise ValueError(f"unknown dataset source {data_cfg.source!r}")


def _yaml_all_bands(name: str) -> list[str]:
    from geocv.config import REPO_ROOT, load_yaml

    return [str(b) for b in load_yaml(REPO_ROOT / "configs" / "datasets" / f"{name}.yaml")["all_bands"]]


def tiles_from_yaml(ds_y: dict, split: str, bands: Sequence[str] | None = None, *, label_condition: str = "clean") -> TileSource:
    """Tile source straight from a dataset YAML mapping (used by the subset CLI and the noise generator)."""
    from geocv.config import DataConfig, SubsetFiles, data_root

    root = ds_y.get("root")
    root = str(data_root() / ds_y["name"]) if root is None else str(root).replace("${GEOCV_DATA}", str(data_root()))
    kwargs = dict(ds_y.get("source_kwargs") or {})
    if str(ds_y.get("source", "geobench_v2")) == "chips":
        kwargs.setdefault("all_bands", [str(b) for b in ds_y["all_bands"]])
        kwargs.setdefault("real_conditions", list(ds_y.get("real_conditions") or []))
        if label_condition != "clean":
            kwargs["label_condition"] = label_condition
    cfg = DataConfig(
        name=str(ds_y["name"]), source=str(ds_y.get("source", "geobench_v2")), root=root, masks_dir="",
        num_classes=int(ds_y["num_classes"]), ignore_index=int(ds_y["ignore_index"]),
        class_names=[str(c) for c in ds_y.get("class_names") or []], tile_size=int(ds_y.get("tile_size", 512)),
        crop_size=int(ds_y.get("crop_size", 224)), n_tiles_per_axis=int(ds_y.get("n_tiles_per_axis", 3)),
        resolution_m=float(ds_y.get("resolution_m", 0.0)),
        subsets=SubsetFiles(None, "", "", int(ds_y.get("boundary_d_px", 3))), source_kwargs=kwargs,
        eval_batch_size=1, num_workers=0,
    )
    return make_tiles(cfg, split, bands or [str(b) for b in ds_y["all_bands"]], label_condition=label_condition)


def list_tile_ids(ds_y: dict, split: str) -> list[str]:
    return list(tiles_from_yaml(ds_y, split).tile_ids)


def iter_clean_masks(ds_y: dict, split: str) -> Iterator[tuple[str, np.ndarray]]:
    """``(tile_id, mask)`` pairs of one split; the iterator ``geocv.noise`` calibrates and generates from."""
    tiles = tiles_from_yaml(ds_y, split)
    for i, tid in enumerate(tiles.tile_ids):
        _, mask, _ = tiles[i]
        yield tid, mask.numpy().astype(np.int64)
