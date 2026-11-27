"""SEN12MS + IEEE GRSS DFC2020 (Schmitt et al. 2019, 2020): the MODIS-vs-10 m real-noise pair, block D3.

Raw layout (IEEE DataPort 10.21227/rha7-m332). Two forms are accepted, VERIFIED on the download:

    <raw>/ROIs0000_validation/{s1_validation,s2_validation,lc_validation,dfc_validation}/
        ROIs0000_validation_<kind>_<n>_p<m>.tif          kind = s1 | s2 | lc | dfc, same stem per patch
    <raw>/ROIs0000_test/{s1_test,s2_test,lc_test,dfc_test}/ROIs0000_test_<kind>_<n>_p<m>.tif   (contest layout)
    <raw>/DFC_Public_Dataset/ROIs0000_<season>/{s1,s2,lc,dfc}_<scene>/ROIs0000_<season>_<kind>_<scene>_p<m>.tif
                                                                                              (post-contest release)

The DataPort page today serves the validation set in the contest layout (four zips) but the test images only inside
``DFC_Public_Dataset.zip``, the post-contest release of all 6,114 patches organised by season and scene. When
``ROIs0000_test/`` is absent the test set is recovered from the public release as its complement of the validation
patches (matched by the Sentinel-2 raster bytes; 986 + 5,128 = 6,114, checked at build time). The mapping is written
to ``<raw>/public_split.json``.

``s2`` 13 bands uint16 (L1C B01..B12 with B8A), ``s1`` 2 bands float64 (VV, VH in dB; cast to float32), 256 px, 10 m.
``dfc`` is the 10 m semi-manual label (the CLEAN reference), int32 in the DFC2020 simplified IGBP scheme 1..10
(1 forest, 2 shrubland, 3 savanna, 4 grassland, 5 wetlands, 6 croplands, 7 urban/built-up, 8 snow/ice, 9 barren,
10 water). ``lc`` is the SEN12MS 4-band MODIS label (IGBP, LCCS LC, LCCS LU, LCCS SH); band 1 holds the raw IGBP
codes 1..17 and is collapsed with the contest's own table (``IGBP2DFC`` in the release's dfc_sen12ms_dataset.py) to the
same 1..10 scheme: the REAL weak label, condition ``modis``. Savanna (3) and snow/ice (8) never occur in ``dfc`` and
map to ignore, as does 0 (no data); the eight remaining classes map to 0..7 in that order. In the weak layer the
MODIS savanna and snow pixels therefore become ignore (their share is recorded in meta.json as ``modis_ignored_frac``).

Splits: train and validation are drawn from the 986 validation patches (seeded shuffle, 100 held out as our
validation split, so 886 / 100), test is the 5,128 test patches (``--n-test`` caps it). The ``modis`` layer is
written for train and validation; test always scores the 10 m label.

    python -I -m geocv.data.dfc2020 build --raw ~/data/geocv_raw/dfc2020 --out ~/data/geocv/dfc2020
    python -I -m geocv.data.dfc2020 stats --root ~/data/geocv/dfc2020
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from geocv.data.chips import ChipArrayTiles, band_stats, write_chips, write_meta

IGNORE = 255
S2_BANDS = ("COASTAL_AEROSOL", "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3", "NIR_BROAD",
            "NIR_NARROW", "WATER_VAPOR", "CIRRUS", "SWIR_1", "SWIR_2")
S1_BANDS = ("VV", "VH")
BANDS = S2_BANDS + S1_BANDS
CLASS_NAMES = ("forest", "shrubland", "grassland", "wetlands", "croplands", "urban", "barren", "water")
REAL_CONDITIONS = ("modis",)
# DFC2020 simplified IGBP code -> our class (3 savanna and 8 snow/ice absent from DFC2020, 0 no data: ignore).
DFC_TO_8 = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4, 7: 5, 9: 6, 10: 7}
# MODIS IGBP 1..17 -> DFC2020 simplified 1..10 (table copied from the release's dfc_sen12ms_dataset.py, IGBP2DFC)
IGBP_TO_DFC = np.array([0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 6, 8, 9, 10], np.int64)
SEED = 0
N_VAL = 100
KINDS = ("s1", "s2", "lc", "dfc")
_STEM_RE = re.compile(r"^(ROIs\d+_\w+?)_(s1|s2|lc|dfc)_(\d+)_p(\d+)\.tif$")
_PUBLIC_RE = re.compile(r"^(ROIs\d+_[a-z]+)_(s1|s2|lc|dfc)_([A-Za-z]+)_p(\d+)\.tif$")


def _lut(mapping: dict[int, int]) -> np.ndarray:
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in mapping.items():
        lut[k] = v
    return lut


LABEL_LUT = _lut(DFC_TO_8)


def _public_patches(raw: Path) -> list[tuple[str, dict[str, Path]]]:
    """All patches of the post-contest release ``<raw>/DFC_Public_Dataset`` (season/scene layout)."""
    root = raw / "DFC_Public_Dataset"
    found: dict[str, dict[str, Path]] = {}
    for p in sorted(root.glob("ROIs0000_*/*_*/*.tif")):
        m = _PUBLIC_RE.match(p.name)
        if m:
            found.setdefault(f"{m.group(1)}_{m.group(3)}_p{m.group(4)}", {})[m.group(2)] = p
    return [(pid, files) for pid, files in sorted(found.items()) if set(files) == set(KINDS)]


def _raster_digest(path: Path) -> str:
    import hashlib
    import rasterio

    with rasterio.open(path) as f:
        return hashlib.sha1(f.read().tobytes()).hexdigest()


def _test_from_public(raw: Path, validation: Sequence[tuple[str, dict[str, Path]]]) -> list[tuple[str, dict[str, Path]]]:
    """The official test set recovered from the public release: every public patch that is not a validation patch
    (matched on the Sentinel-2 raster bytes). Writes ``<raw>/public_split.json``."""
    public = _public_patches(raw)
    if not public:
        raise FileNotFoundError(f"{raw}: neither ROIs0000_test/ nor DFC_Public_Dataset/ with s1,s2,lc,dfc per patch")
    by_digest: dict[str, str] = {}
    for pid, files in public:
        by_digest.setdefault(_raster_digest(files["s2"]), pid)
    val_pids = {by_digest.get(_raster_digest(files["s2"])) for _, files in validation}
    unmatched = sum(1 for v in val_pids if v is None)
    if unmatched:
        raise ValueError(f"{unmatched} validation patches have no byte-identical s2 raster in DFC_Public_Dataset")
    test = [(pid, files) for pid, files in public if pid not in val_pids]
    if len(test) != len(public) - len(validation):
        raise ValueError(f"public {len(public)} - validation {len(validation)} != test {len(test)}: duplicate rasters")
    (raw / "public_split.json").write_text(json.dumps({
        "public_patches": len(public), "validation_matched": len(validation), "test": len(test),
        "test_patch_ids": [pid for pid, _ in test]}, indent=0))
    return test


def _patches(raw: Path, part: str) -> list[tuple[str, dict[str, Path]]]:
    """``(patch_id, {kind: path})`` for every patch of ``part`` (validation | test) that has all four files."""
    root = raw / f"ROIs0000_{part}"
    if not root.is_dir():
        if part == "test" and (raw / "DFC_Public_Dataset").is_dir():
            return _test_from_public(raw, _patches(raw, "validation"))
        raise FileNotFoundError(f"{root} missing (IEEE DataPort DFC2020 {part} archive, extracted)")
    found: dict[str, dict[str, Path]] = {}
    for kind in KINDS:
        d = root / f"{kind}_{part}"
        if not d.is_dir():
            raise FileNotFoundError(f"{d} missing")
        for p in sorted(d.glob("*.tif")):
            m = _STEM_RE.match(p.name)
            if not m:
                continue
            pid = f"{m.group(1)}_{m.group(3)}_p{m.group(4)}"
            found.setdefault(pid, {})[kind] = p
    out = [(pid, files) for pid, files in sorted(found.items()) if set(files) == set(KINDS)]
    if not out:
        raise FileNotFoundError(f"{root}: no patch has all of {KINDS}")
    return out


def _read_patch(files: dict[str, Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import rasterio

    with rasterio.open(files["s2"]) as f:
        s2 = f.read().astype(np.float32)
    with rasterio.open(files["s1"]) as f:
        s1 = f.read().astype(np.float32)
    with rasterio.open(files["dfc"]) as f:
        dfc = f.read(1)
    with rasterio.open(files["lc"]) as f:
        lc = f.read(1).astype(np.int64)          # band 1 = MODIS IGBP (the SEN12MS 4-band label file)
        if f.count == 4 or lc.max() > 10:
            lc = IGBP_TO_DFC[lc.clip(0, 17)]      # raw IGBP 1..17 -> simplified 1..10
    if s2.shape[0] != len(S2_BANDS) or s1.shape[0] != len(S1_BANDS):
        raise ValueError(f"{files['s2'].name}: s2 {s2.shape[0]} / s1 {s1.shape[0]} bands, expected 13 / 2")
    if not (s2.shape[1:] == s1.shape[1:] == dfc.shape == lc.shape):
        raise ValueError(f"{files['s2'].name}: raster shapes differ")
    img = np.concatenate([s2, s1], axis=0)
    return img, LABEL_LUT[dfc.astype(np.int64).clip(0, 255)], LABEL_LUT[lc.clip(0, 255)]


def _stack(patches: Sequence[tuple[str, dict[str, Path]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    imgs, cleans, weaks, ids = [], [], [], []
    for pid, files in patches:
        im, cl, wk = _read_patch(files)
        imgs.append(im)
        cleans.append(cl)
        weaks.append(wk)
        ids.append(pid)
    return np.stack(imgs), np.stack(cleans), np.stack(weaks), ids


def build_chips(raw: Path, out: Path, *, seed: int = SEED, n_val: int = N_VAL, n_train: int | None = None,
                n_test: int | None = None) -> dict:
    """Convert the DFC2020 validation (-> train / validation) and test archives into the chip-array layout."""
    out.mkdir(parents=True, exist_ok=True)
    val_patches = _patches(raw, "validation")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(val_patches))
    held = [val_patches[i] for i in order[:n_val]]
    train = [val_patches[i] for i in order[n_val:]]
    if n_train is not None:
        train = train[:n_train]
    test = _patches(raw, "test")
    if n_test is not None:
        test = [test[i] for i in np.random.default_rng(seed + 1).permutation(len(test))[:n_test]]
    meta: dict = {"source": "IEEE DataPort doi:10.21227/rha7-m332 (DFC2020) over SEN12MS (mediaTUM 10.14459/2019mp1474000)",
                  "citation": "Schmitt et al., IGARSS 2019 / ISPRS Annals 2020, DFC2020 weakly supervised land cover",
                  "seed": seed, "chip": None, "bands": list(BANDS), "classes": list(CLASS_NAMES), "ignore": IGNORE,
                  "dfc_to_8": DFC_TO_8, "real_conditions": list(REAL_CONDITIONS),
                  "clean_layer": "dfc (10 m semi-manual)", "real_layers": {"modis": "lc (MODIS IGBP 500 m resampled)"},
                  "splits": {}}
    for split, patches, with_real in (("train", train, True), ("validation", held, True), ("test", test, False)):
        if not patches:
            raise ValueError(f"{split}: no patches")
        img, clean, weak, ids = _stack(patches)
        meta["chip"] = int(img.shape[-1])
        write_chips(out, split, img, clean, ids, {"modis": weak} if with_real else None)
        meta["splits"][split] = {"n": len(ids), "source_part": "validation" if split != "test" else "test",
                                 "modis_ignored_frac": float(((weak == IGNORE) & (clean != IGNORE)).mean())}
    if (raw / "public_split.json").is_file():
        meta["test_source"] = "DFC_Public_Dataset complement of the validation patches (public_split.json)"
    write_meta(out, meta)
    return meta


class DFC2020Tiles(ChipArrayTiles):
    def __init__(self, root: str | Path, split: str, bands: Sequence[str], source_kwargs: dict, ignore_index: int) -> None:
        super().__init__("dfc2020", root, split, bands, source_kwargs, ignore_index, all_bands=BANDS,
                         real_conditions=REAL_CONDITIONS)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="convert the DFC2020 archives into chip arrays")
    b.add_argument("--raw", required=True, type=Path,
                   help="folder holding ROIs0000_validation/ and ROIs0000_test/ (or DFC_Public_Dataset/ for the test images)")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--n-val", type=int, default=N_VAL)
    b.add_argument("--n-train", type=int, default=None)
    b.add_argument("--n-test", type=int, default=None)
    s = sub.add_parser("stats", help="per-band train mean/std (raw units)")
    s.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        meta = build_chips(a.raw.expanduser(), a.out.expanduser(), seed=a.seed, n_val=a.n_val, n_train=a.n_train,
                           n_test=a.n_test)
        print(json.dumps(meta["splits"], indent=1))
    else:
        print(json.dumps(band_stats(a.root.expanduser()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
