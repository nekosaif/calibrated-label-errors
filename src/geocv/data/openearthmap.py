"""OpenEarthMap (Xia et al., WACV 2023): sub-metre RGB land cover, 8 classes, block D7 (synthetic noise only).

Raw layout (Zenodo 10.5281/zenodo.7223446, ``OpenEarthMap.zip``)::

    <raw>/OpenEarthMap_wo_xBD/<region>/images/<name>.tif     RGB uint8, 0.25-0.5 m, mostly 1024 px
    <raw>/OpenEarthMap_wo_xBD/<region>/labels/<name>.tif     uint8 class codes
    <raw>/OpenEarthMap_wo_xBD/{train,val,test}.txt           official split lists, one ``<region>/<name>.tif`` per line

The xBD-sourced images are NOT in the zip (CC BY-NC-SA 4.0, xview2.org registration): this build reads the
released zip without them, so the regions are those of ``OpenEarthMap_wo_xBD`` only. VERIFY on data: the split
lists' location and line format (the zip root is assumed) and whether some lists name xBD images (skipped here).

Label codes 0 unknown (ignore), 1 bareland, 2 rangeland, 3 developed space, 4 road, 5 tree, 6 water,
7 agriculture land, 8 building, mapped 1..8 -> 0..7. Each image is cut into non-overlapping 512 px tiles;
images whose side is not a multiple of 512 are skipped. Fixed seeded subset: 1,000 train, 250 validation and
2,000 test tiles. No real weak-label layer exists (``REAL_CONDITIONS`` empty).

Split rule (verified on the release): the official ``test.txt`` images ship WITHOUT labels (the
benchmark withholds them), so the labelled images are re-split by image key: our test tiles come from the official
``val.txt`` images, and our validation tiles from a seeded hold-out of one fifth of the ``train.txt`` images (by
whole image, never by tile, so no image straddles two splits).

    python -I -m geocv.data.openearthmap build --raw ~/data/geocv_raw/openearthmap --out ~/data/geocv/openearthmap
    python -I -m geocv.data.openearthmap stats --root ~/data/geocv/openearthmap
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from geocv.data.chips import ChipArrayTiles, band_stats, write_chips, write_meta

IGNORE = 255
BANDS = ("red", "green", "blue")
CLASS_NAMES = ("bareland", "rangeland", "developed_space", "road", "tree", "water", "agriculture", "building")
REAL_CONDITIONS: tuple[str, ...] = ()
CHIP = 512
SEED = 0
COUNTS = {"train": 1000, "validation": 250, "test": 2000}
SPLIT_LIST = {"train": "train.txt", "validation": "val.txt", "test": "test.txt"}
SUBDIR = "OpenEarthMap_wo_xBD"
OEM_TO_8 = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}


def _lut(mapping: dict[int, int]) -> np.ndarray:
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in mapping.items():
        lut[k] = v
    return lut


LABEL_LUT = _lut(OEM_TO_8)


def _root(raw: Path) -> Path:
    d = raw / SUBDIR
    if not d.is_dir():
        raise FileNotFoundError(f"{d} missing (Zenodo 10.5281/zenodo.7223446 OpenEarthMap.zip, extracted)")
    return d


def _listed(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    """``(key, image, label)`` of every listed image whose files exist (xBD images absent from the zip are skipped)."""
    lst = root / SPLIT_LIST[split]
    if not lst.is_file():
        raise FileNotFoundError(f"{lst} missing (official split list)")
    out = []
    for line in lst.read_text().splitlines():
        rel = line.strip()
        if not rel:
            continue
        region, name = rel.split("/", 1) if "/" in rel else (rel.split("_")[0], rel)
        img, lab = root / region / "images" / name, root / region / "labels" / name
        if img.is_file() and lab.is_file():
            out.append((rel[: -len(".tif")] if rel.endswith(".tif") else rel, img, lab))
    if not out:
        raise FileNotFoundError(f"{lst}: none of the listed images exist under {root}")
    return out


def _windows(root: Path, split: str, chip: int) -> list[tuple[str, Path, Path, int, int]]:
    import rasterio

    out = []
    for key, img, lab in _listed(root, split):
        with rasterio.open(img) as f:
            h, w, c = f.height, f.width, f.count
        if c != len(BANDS) or h % chip or w % chip:
            continue
        for y in range(0, h, chip):
            for x in range(0, w, chip):
                out.append((key, img, lab, y, x))
    return out


def _draw(wins, n: int, chip: int, rng: np.random.Generator, what: str):
    import rasterio
    from rasterio.windows import Window

    img = np.zeros((n, len(BANDS), chip, chip), np.uint8)
    clean = np.zeros((n, chip, chip), np.uint8)
    ids: list[str] = []
    for k in rng.permutation(len(wins)):
        if len(ids) == n:
            break
        key, ip, lp, y, x = wins[k]
        win = Window(x, y, chip, chip)
        with rasterio.open(ip) as f:
            im = f.read(window=win)
        with rasterio.open(lp) as f:
            lab = LABEL_LUT[f.read(1, window=win)]
        if (lab == IGNORE).all():
            continue
        img[len(ids)] = im
        clean[len(ids)] = lab
        ids.append(f"{key.replace('/', '__')}_y{y:05d}_x{x:05d}")
    if len(ids) < n:
        raise ValueError(f"{what}: only {len(ids)} tiles for {n} requested")
    return img, clean, ids


def build_chips(raw: Path, out: Path, *, counts: dict[str, int] = COUNTS, seed: int = SEED, chip: int = CHIP) -> dict:
    root = _root(raw)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source": "https://doi.org/10.5281/zenodo.7223446 (OpenEarthMap_wo_xBD; xBD images not included)",
                  "citation": "Xia, Yokoya, Adriano, Broni-Bediako, WACV 2023, doi:10.1109/WACV56688.2023.00619",
                  "seed": seed, "chip": chip, "bands": list(BANDS), "classes": list(CLASS_NAMES), "ignore": IGNORE,
                  "oem_to_8": OEM_TO_8, "real_conditions": list(REAL_CONDITIONS), "splits": {}}
    # Official test labels are withheld: test <- official val images; validation <- 1/5 of train images (by key).
    train_w = _windows(root, "train", chip)
    keys = sorted({w[0] for w in train_w})
    hold = set(np.random.default_rng(seed + 100).choice(keys, size=max(1, len(keys) // 5), replace=False).tolist())
    source = {"train": [w for w in train_w if w[0] not in hold],
              "validation": [w for w in train_w if w[0] in hold],
              "test": _windows(root, "validation", chip)}
    meta["split_rule"] = ("official test labels withheld; test = official val images, validation = seeded 1/5 "
                          "hold-out of train images by image key")
    for i, (split, n) in enumerate(counts.items()):
        wins = source[split]
        img, clean, ids = _draw(wins, n, chip, np.random.default_rng(seed + i), split)
        write_chips(out, split, img, clean, ids, None)
        meta["splits"][split] = {"n": len(ids), "images_in_source": len({w[0] for w in wins}), "windows": len(wins)}
    write_meta(out, meta)
    return meta


class OpenEarthMapTiles(ChipArrayTiles):
    def __init__(self, root: str | Path, split: str, bands: Sequence[str], source_kwargs: dict, ignore_index: int) -> None:
        super().__init__("openearthmap", root, split, bands, source_kwargs, ignore_index, all_bands=BANDS,
                         real_conditions=REAL_CONDITIONS)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="cut the official splits into 512 px tiles and draw the fixed subset")
    b.add_argument("--raw", required=True, type=Path, help="folder holding OpenEarthMap_wo_xBD/")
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
