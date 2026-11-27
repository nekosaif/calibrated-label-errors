"""Chesapeake Land Cover (CVPR 2019 release, Robinson et al., doi:10.1109/CVPR.2019.01301), block D1.

Source: LILA BC ``lcmcvpr2019/cvpr_chesapeake_landcover`` (torchgeo ``ChesapeakeCVPR`` layout):
``<raw>/<state>_1m_2013_extended-debuffered-{train,val,test}_tiles/<stem>_{naip-new,lc,nlcd}.tif``.
Pair: the 1 m Chesapeake Conservancy label (``lc``, the CLEAN label) and the NLCD 2011 30 m product resampled to 1 m
(``nlcd``, the REAL weak label, condition ``nlcd``), on the same NAIP 2013 footprint.

Build (once, on the master; chips go to the chip-array layout of ``geocv.data.chips``)::

    python -I -m geocv.data.chesapeake build --raw ~/data/geocv_raw/chesapeake_cvpr --out $GEOCV_DATA/chesapeake [--state de]

Delaware only by default (smallest state, 10.8 GB naip-new + lc + nlcd, 82 / 5 / 20 release tiles): 1,000 train /
250 validation / 1,000 test chips of 256 px drawn once (seed 0) from non-overlapping windows that are fully labelled in
both layers, train / validation / test from the release's own tile folders, so no tile is shared across splits. One
state keeps one NAIP acquisition and one labelling campaign, the single-state setting of Rolf et al. 2022.

Class sets (the four CVPR classes): 1 m ``lc`` 1 water, 2 tree canopy / forest, 3 low vegetation / field, 4 barren,
5 impervious (other), 6 impervious (road), 0 and 15 no data; barren and both impervious codes collapse to impervious.
NLCD -> four classes as the DFC2021 MSD baseline (github.com/calebrob6/dfc2021-msd-baseline, NLCD_IDX_TO_REDUCED_LC_MAP):
11 water; 41 42 43 52 90 95 tree canopy; 21 71 81 82 low vegetation; 22 23 24 31 impervious; 0 and 12 ignore.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from geocv.data.chips import ChipArrayTiles, band_stats, draw_windows, write_chips, write_meta

IGNORE = 255
BANDS = ("red", "green", "blue", "nir")          # NAIP band order of the release's naip-new layer
CLASS_NAMES = ("water", "tree_canopy", "low_vegetation", "impervious")
REAL_CONDITIONS = ("nlcd",)
RELEASE_SPLIT = {"train": "train", "validation": "val", "test": "test"}
CHIP = 256
COUNTS = {"train": 1000, "validation": 250, "test": 1000}
SEED = 0
LC_TO_4 = {1: 0, 2: 1, 3: 2, 4: 3, 5: 3, 6: 3}
NLCD_TO_4 = {11: 0, 21: 2, 22: 3, 23: 3, 24: 3, 31: 3, 41: 1, 42: 1, 43: 1, 52: 1, 71: 2, 81: 2, 82: 2, 90: 1, 95: 1}
SOURCE = "https://lila.science/datasets/chesapeakelandcover (lcmcvpr2019/cvpr_chesapeake_landcover)"
CITATION = "Robinson et al., CVPR 2019, doi:10.1109/CVPR.2019.01301"


def lut(mapping: dict[int, int]) -> np.ndarray:
    out = np.full(256, IGNORE, np.uint8)
    for k, v in mapping.items():
        out[k] = v
    return out


LC_LUT, NLCD_LUT = lut(LC_TO_4), lut(NLCD_TO_4)


def _tile_dir(raw: Path, state: str, split: str) -> Path:
    hits = sorted(raw.glob(f"{state}_1m_*_extended-debuffered-{RELEASE_SPLIT[split]}_tiles"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{raw}: expected one {RELEASE_SPLIT[split]} tile folder for state {state!r}, found {hits}")
    return hits[0]


def _candidates(tile_dir: Path, chip: int) -> list[tuple[str, int, int]]:
    """Non-overlapping ``chip`` windows fully labelled in both the 1 m and the NLCD layer."""
    import rasterio

    out: list[tuple[str, int, int]] = []
    for lc_path in sorted(tile_dir.glob("*_lc.tif")):
        stem = lc_path.name[: -len("_lc.tif")]
        with rasterio.open(lc_path) as a, rasterio.open(tile_dir / f"{stem}_nlcd.tif") as b, \
                rasterio.open(tile_dir / f"{stem}_naip-new.tif") as c:
            if not (a.shape == b.shape == c.shape and a.transform == b.transform == c.transform):
                raise ValueError(f"{stem}: lc / nlcd / naip-new grids differ")
            ok = (LC_LUT[a.read(1)] != IGNORE) & (NLCD_LUT[b.read(1)] != IGNORE)
        h, w = ok.shape
        for y in range(0, h - chip + 1, chip):
            for x in range(0, w - chip + 1, chip):
                if ok[y:y + chip, x:x + chip].all():
                    out.append((stem, y, x))
    return out


def build_chips(raw: Path, out: Path, *, state: str = "de", counts: dict[str, int] = COUNTS, seed: int = SEED,
                chip: int = CHIP) -> dict:
    """Draw the chips of every split once (seeded shuffle of all valid windows; a window with an all-zero NAIP pixel
    is skipped) and write the chip-array layout."""
    import rasterio
    from rasterio.windows import Window

    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source": SOURCE, "citation": CITATION, "state": state, "seed": seed, "chip": chip,
                  "bands": list(BANDS), "classes": list(CLASS_NAMES), "ignore": IGNORE, "lc_to_4": LC_TO_4,
                  "nlcd_to_4": NLCD_TO_4, "real": {"nlcd": "NLCD 2011 30 m product resampled to 1 m (release nlcd layer)"},
                  "splits": {}}
    for i, (split, n) in enumerate(counts.items()):
        tile_dir = _tile_dir(raw, state, split)
        cands = _candidates(tile_dir, chip)
        rng = np.random.default_rng(seed + i)
        order = rng.permutation(len(cands))
        images = np.zeros((n, len(BANDS), chip, chip), np.uint8)
        lc = np.zeros((n, chip, chip), np.uint8)
        nlcd = np.zeros((n, chip, chip), np.uint8)
        ids: list[str] = []
        for k in order:
            if len(ids) == n:
                break
            stem, y, x = cands[k]
            win = Window(x, y, chip, chip)
            with rasterio.open(tile_dir / f"{stem}_naip-new.tif") as f:
                im = f.read(window=win)
            if im.shape[0] < len(BANDS) or (im[:len(BANDS)] == 0).all(axis=0).any():
                continue
            with rasterio.open(tile_dir / f"{stem}_lc.tif") as f:
                lc[len(ids)] = LC_LUT[f.read(1, window=win)]
            with rasterio.open(tile_dir / f"{stem}_nlcd.tif") as f:
                nlcd[len(ids)] = NLCD_LUT[f.read(1, window=win)]
            images[len(ids)] = im[:len(BANDS)]
            ids.append(f"{stem}_y{y:05d}_x{x:05d}")
        if len(ids) < n:
            raise ValueError(f"{split}: only {len(ids)} valid chips of {n} requested in {tile_dir}")
        write_chips(out, split, images, lc, ids, real={"nlcd": nlcd})
        meta["splits"][split] = {"tile_dir": tile_dir.name, "release_tiles": len(sorted(tile_dir.glob("*_lc.tif"))),
                                 "candidates": len(cands), "chips": n, "tiles_used": len({t.rsplit("_y", 1)[0] for t in ids})}
    write_meta(out, meta)
    return meta


class ChesapeakeTiles(ChipArrayTiles):
    """``TileSource`` over the Chesapeake chips (raw NAIP counts, 1 m label; NLCD layer under ``label_condition='nlcd'``)."""

    def __init__(self, root: str | Path, split: str, bands: Sequence[str], source_kwargs: dict, ignore_index: int) -> None:
        super().__init__("chesapeake", root, split, bands, source_kwargs, ignore_index, all_bands=BANDS,
                         real_conditions=REAL_CONDITIONS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="draw the chips once and write the chip-array layout")
    b.add_argument("--raw", required=True, type=Path, help="folder holding <state>_1m_*_extended-debuffered-*_tiles/")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--state", default="de")
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--chip", type=int, default=CHIP)
    b.add_argument("--n-train", type=int, default=COUNTS["train"])
    b.add_argument("--n-val", type=int, default=COUNTS["validation"])
    b.add_argument("--n-test", type=int, default=COUNTS["test"])
    s = sub.add_parser("stats", help="per-band train mean / std in raw counts")
    s.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        counts = {"train": a.n_train, "validation": a.n_val, "test": a.n_test}
        meta = build_chips(a.raw.expanduser(), a.out.expanduser(), state=a.state, seed=a.seed, chip=a.chip, counts=counts)
        print(json.dumps(meta["splits"], indent=1))
    else:
        print(json.dumps(band_stats(a.root.expanduser()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
