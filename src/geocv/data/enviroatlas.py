"""EnviroAtlas (Rolf et al. 2022): the NLCD-vs-1 m real-noise pair in four US cities, block D4.

Raw layout (Zenodo 10.5281/zenodo.5778193, ``torchgeo.datasets.EnviroAtlas`` layout)::

    <raw>/enviroatlas_lotp/<city>/<tile>_a_naip.tif            NAIP RGBN uint8, 1 m
    <raw>/enviroatlas_lotp/<city>/<tile>_h_highres_labels.tif  EPA 1 m land cover (the CLEAN reference)
    <raw>/enviroatlas_lotp/<city>/<tile>_b_nlcd.tif            NLCD 30 m resampled to 1 m (the REAL weak label, ``nlcd``)

Cities: pittsburgh_pa-2010_1m, durham_nc-2012_1m, austin_tx-2012_1m, phoenix_az-2010_1m. File name prefixes are the
tile keys; torchgeo's ``spatial_index.geojson`` is not needed. VERIFY on data: the exact per-tile suffixes
(``_a_naip``, ``_b_nlcd``, ``_h_highres_labels``) and the NAIP band order (RGBN assumed).

EPA high-resolution classes (torchgeo HR map): 0 nodata, 10 water, 20 impervious surface, 30 soil and barren,
40 trees and forest, 52 shrubs, 70 grass and herbaceous, 80 agriculture, 91 woody wetlands, 92 emergent wetlands.
Both layers collapse to the Chesapeake four classes (water, tree canopy, low vegetation, impervious) so the pair is
read on the same class set as block D1: EPA 10 -> 0, 40 / 91 -> 1, 30 / 52 / 70 / 80 / 92 -> 2, 20 -> 3, 0 ignore;
NLCD 11 -> 0, 41 / 42 / 43 / 52 / 90 / 95 -> 1, 21 / 71 / 81 / 82 -> 2, 22 / 23 / 24 / 31 -> 3, 0 and 12 ignore.

Split by city as Rolf et al.: train / validation chips drawn from Pittsburgh (seeded, 1,000 / 250), test chips from
the other three cities in equal thirds (seeded, 1,000). 256 px chips, bands ``red, green, blue, nir``. The ``nlcd``
layer is written for train and validation only; test always scores the EPA 1 m label.

    python -I -m geocv.data.enviroatlas build --raw ~/data/geocv_raw/enviroatlas --out ~/data/geocv/enviroatlas
    python -I -m geocv.data.enviroatlas stats --root ~/data/geocv/enviroatlas
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from geocv.data.chips import ChipArrayTiles, band_stats, draw_windows, write_chips, write_meta

IGNORE = 255
BANDS = ("red", "green", "blue", "nir")
CLASS_NAMES = ("water", "tree_canopy", "low_vegetation", "impervious")
REAL_CONDITIONS = ("nlcd",)
CHIP = 256
SEED = 0
TRAIN_CITY = "pittsburgh_pa-2010_1m"
TEST_CITIES = ("durham_nc-2012_1m", "austin_tx-2012_1m", "phoenix_az-2010_1m")
COUNTS = {"train": 1000, "validation": 250, "test": 1000}
EPA_TO_4 = {10: 0, 40: 1, 91: 1, 30: 2, 52: 2, 70: 2, 80: 2, 92: 2, 20: 3}
NLCD_TO_4 = {11: 0, 41: 1, 42: 1, 43: 1, 52: 1, 90: 1, 95: 1, 21: 2, 71: 2, 81: 2, 82: 2, 22: 3, 23: 3, 24: 3, 31: 3}
SUFFIX = {"naip": "_a_naip.tif", "clean": "_h_highres_labels.tif", "nlcd": "_b_nlcd.tif"}


def _lut(mapping: dict[int, int]) -> np.ndarray:
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in mapping.items():
        lut[k] = v
    return lut


# The release's ``_b_nlcd`` raster stores NLCD class INDICES 1..16 in the standard NLCD order (torchgeo
# convention), not the 11..95 codes; verified by cross-tabulating one Pittsburgh tile against the
# EPA 1 m labels (index 1 is water, 3-6 developed, 8-10 forest, 12-14 grass and crops). Raw codes above 16 are
# accepted too, so a raster that carries codes maps the same way.
NLCD_INDEX_CODES = (0, 11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95)
NLCD_INDEX_TO_4 = {i: NLCD_TO_4[c] for i, c in enumerate(NLCD_INDEX_CODES) if c in NLCD_TO_4}
EPA_LUT, NLCD_LUT = _lut(EPA_TO_4), _lut({**NLCD_TO_4, **NLCD_INDEX_TO_4})


# Verified on the Zenodo release: one directory per city AND per official split,
# ``<city>-<split>_tiles-debuffered`` with split in train (Pittsburgh only), val, val5, test. The 1 m labels
# (``_h_highres_labels``) exist in every directory; every split directory of a city is pooled here, because the
# chip-level split of this study is by city (train / validation from Pittsburgh, test from the other three).
SPLIT_DIRS = ("train", "val", "val5", "test")


def _tiles(raw: Path, city: str) -> list[tuple[str, Path]]:
    base = raw / "enviroatlas_lotp"
    dirs = [base / f"{city}-{sp}_tiles-debuffered" for sp in SPLIT_DIRS]
    dirs = [d for d in dirs if d.is_dir()] or ([base / city] if (base / city).is_dir() else [])
    if not dirs:
        raise FileNotFoundError(f"{base}/{city}-*_tiles-debuffered missing (Zenodo 10.5281/zenodo.5778193, extracted)")
    out = []
    for d in dirs:
        tag = d.name[len(city) + 1:].split("_", 1)[0] if d.name.startswith(city + "-") else "all"   # train | val | val5 | test
        for p in sorted(d.glob(f"*{SUFFIX['naip']}")):
            stem = p.name[: -len(SUFFIX["naip"])]
            if all((d / f"{stem}{s}").is_file() for s in SUFFIX.values()):
                out.append((f"{city}/{tag}/{stem}", d / stem))   # the same tile name recurs across split directories
    if not out:
        raise FileNotFoundError(f"{city}: no tile has all of {sorted(SUFFIX.values())}")
    return out


def _candidates(tiles: Sequence[tuple[str, Path]], chip: int, rng: np.random.Generator) -> list[tuple[str, Path, int, int]]:
    """Aligned, non-overlapping chip windows on which both label layers are valid everywhere."""
    import rasterio

    out: list[tuple[str, Path, int, int]] = []
    for key, stem in tiles:
        with rasterio.open(f"{stem}{SUFFIX['clean']}") as a, rasterio.open(f"{stem}{SUFFIX['nlcd']}") as b, \
                rasterio.open(f"{stem}{SUFFIX['naip']}") as c:
            if not (a.shape == b.shape == c.shape):
                raise ValueError(f"{key}: label / NLCD / NAIP grids differ")
            ok = (EPA_LUT[a.read(1)] != IGNORE) & (NLCD_LUT[b.read(1)] != IGNORE)
        for y, x in draw_windows(ok.shape[0], ok.shape[1], chip, rng):
            if ok[y:y + chip, x:x + chip].all():
                out.append((key, stem, y, x))
    return out


def _draw(cands: list[tuple[str, Path, int, int]], n: int, chip: int, rng: np.random.Generator, what: str):
    import rasterio
    from rasterio.windows import Window

    img = np.zeros((n, len(BANDS), chip, chip), np.uint8)
    clean = np.zeros((n, chip, chip), np.uint8)
    weak = np.zeros((n, chip, chip), np.uint8)
    ids: list[str] = []
    for k in rng.permutation(len(cands)):
        if len(ids) == n:
            break
        key, stem, y, x = cands[k]
        win = Window(x, y, chip, chip)
        with rasterio.open(f"{stem}{SUFFIX['naip']}") as f:
            im = f.read(window=win)
        if im.shape[0] != len(BANDS) or (im == 0).all(axis=0).any():
            continue
        with rasterio.open(f"{stem}{SUFFIX['clean']}") as f:
            clean[len(ids)] = EPA_LUT[f.read(1, window=win)]
        with rasterio.open(f"{stem}{SUFFIX['nlcd']}") as f:
            weak[len(ids)] = NLCD_LUT[f.read(1, window=win)]
        img[len(ids)] = im
        ids.append(f"{key}_y{y:05d}_x{x:05d}")
    if len(ids) < n:
        raise ValueError(f"{what}: only {len(ids)} valid chips for {n} requested")
    return img, clean, weak, ids


def build_chips(raw: Path, out: Path, *, counts: dict[str, int] = COUNTS, seed: int = SEED, chip: int = CHIP) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source": "https://doi.org/10.5281/zenodo.5778193 (enviroatlas_lotp)",
                  "citation": "Rolf et al., UAI 2022, Resolving label uncertainty with implicit posterior models",
                  "seed": seed, "chip": chip, "bands": list(BANDS), "classes": list(CLASS_NAMES), "ignore": IGNORE,
                  "epa_to_4": EPA_TO_4, "nlcd_to_4": NLCD_TO_4, "real_conditions": list(REAL_CONDITIONS),
                  "train_city": TRAIN_CITY, "test_cities": list(TEST_CITIES), "splits": {}}
    # train / validation: disjoint windows of the Pittsburgh tiles
    rng = np.random.default_rng(seed)
    cands = _candidates(_tiles(raw, TRAIN_CITY), chip, rng)
    order = rng.permutation(len(cands))
    n_tr, n_va = counts["train"], counts["validation"]
    pool_tr = [cands[i] for i in order]
    img, clean, weak, ids = _draw(pool_tr, n_tr, chip, np.random.default_rng(seed + 1), "train")
    used = set(ids)
    pool_va = [c for c in pool_tr if f"{c[0]}_y{c[2]:05d}_x{c[3]:05d}" not in used]
    img_v, clean_v, weak_v, ids_v = _draw(pool_va, n_va, chip, np.random.default_rng(seed + 2), "validation")
    write_chips(out, "train", img, clean, ids, {"nlcd": weak})
    write_chips(out, "validation", img_v, clean_v, ids_v, {"nlcd": weak_v})
    meta["splits"]["train"] = {"n": len(ids), "cities": [TRAIN_CITY]}
    meta["splits"]["validation"] = {"n": len(ids_v), "cities": [TRAIN_CITY]}
    # test: equal thirds of the three other cities
    n_te = counts["test"]
    per = [n_te // len(TEST_CITIES)] * len(TEST_CITIES)
    per[-1] += n_te - sum(per)
    parts = []
    for i, (city, n) in enumerate(zip(TEST_CITIES, per)):
        c_rng = np.random.default_rng(seed + 10 + i)
        parts.append(_draw(_candidates(_tiles(raw, city), chip, c_rng), n, chip, c_rng, f"test/{city}"))
    img_t = np.concatenate([p[0] for p in parts])
    clean_t = np.concatenate([p[1] for p in parts])
    ids_t = [t for p in parts for t in p[3]]
    write_chips(out, "test", img_t, clean_t, ids_t, None)
    meta["splits"]["test"] = {"n": len(ids_t), "cities": list(TEST_CITIES), "per_city": per}
    write_meta(out, meta)
    return meta


class EnviroAtlasTiles(ChipArrayTiles):
    def __init__(self, root: str | Path, split: str, bands: Sequence[str], source_kwargs: dict, ignore_index: int) -> None:
        super().__init__("enviroatlas", root, split, bands, source_kwargs, ignore_index, all_bands=BANDS,
                         real_conditions=REAL_CONDITIONS)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="draw the chips of every split from the Zenodo release")
    b.add_argument("--raw", required=True, type=Path, help="folder holding enviroatlas_lotp/<city>/")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--chip", type=int, default=CHIP, help="chip side in px (the plan uses the default)")
    b.add_argument("--n-train", type=int, default=COUNTS["train"])
    b.add_argument("--n-val", type=int, default=COUNTS["validation"])
    b.add_argument("--n-test", type=int, default=COUNTS["test"])
    s = sub.add_parser("stats", help="per-band train mean/std (raw counts)")
    s.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        counts = {"train": a.n_train, "validation": a.n_val, "test": a.n_test}
        meta = build_chips(a.raw.expanduser(), a.out.expanduser(), counts=counts, seed=a.seed, chip=a.chip)
        print(json.dumps(meta["splits"], indent=1))
    else:
        print(json.dumps(band_stats(a.root.expanduser()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
