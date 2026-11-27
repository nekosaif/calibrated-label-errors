"""Extension-dataset build loaders (geocv.data.dfc2020 / enviroatlas / openearthmap) on tiny synthetic rasters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from harness_helpers import ROOT, requires_torch  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from geocv.data import dfc2020 as D, enviroatlas as E, openearthmap as O  # noqa: E402
from geocv.data.chips import band_stats  # noqa: E402


def _tif(path: Path, arr: np.ndarray, dtype=None) -> None:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    dtype = dtype or arr.dtype
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=np.dtype(dtype).name) as f:
        f.write(arr.astype(dtype))


def _meta(out: Path) -> dict:
    return json.loads((out / "chips.json").read_text())


def _check_layout(out: Path, split: str, n: int, n_bands: int, chip: int, real: str | None) -> None:
    img = np.load(out / f"{split}_image.npy")
    clean = np.load(out / f"{split}_clean.npy")
    ids = (out / f"{split}_ids.txt").read_text().split()
    assert img.shape == (n, n_bands, chip, chip) and clean.shape == (n, chip, chip) and clean.dtype == np.uint8
    assert len(ids) == n == len(set(ids))
    if real:
        assert np.load(out / f"{split}_{real}.npy").shape == (n, chip, chip)
    else:
        assert not list(out.glob(f"{split}_*.npy")) or set(p.name for p in out.glob(f"{split}_*.npy")) <= {
            f"{split}_image.npy", f"{split}_clean.npy"}


# ----------------------------------------------------------------------------- DFC2020


def _dfc_raw(raw: Path, n_val: int, n_test: int, px: int = 8) -> None:
    rng = np.random.default_rng(0)
    for part, n in (("validation", n_val), ("test", n_test)):
        for i in range(n):
            stem = f"ROIs0000_{part}_{{}}_{i}_p{i * 7}.tif"
            s2 = rng.integers(0, 10000, (13, px, px)).astype(np.uint16)
            s1 = rng.uniform(-25, 0, (2, px, px)).astype(np.float32)
            dfc = rng.choice([1, 2, 4, 5, 6, 7, 9, 10], (px, px)).astype(np.uint8)
            dfc[0, 0] = 0  # no data -> ignore
            lc = rng.choice([1, 2, 3, 4, 8, 10], (px, px)).astype(np.uint8)  # includes savanna 3 and snow 8
            d = raw / f"ROIs0000_{part}"
            _tif(d / f"s2_{part}" / stem.format("s2"), s2)
            _tif(d / f"s1_{part}" / stem.format("s1"), s1)
            _tif(d / f"dfc_{part}" / stem.format("dfc"), dfc)
            _tif(d / f"lc_{part}" / stem.format("lc"), lc)


def test_dfc2020_build_and_maps(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _dfc_raw(raw, n_val=6, n_test=4)
    assert D.main(["build", "--raw", str(raw), "--out", str(out), "--n-val", "2", "--n-test", "3"]) == 0
    meta = _meta(out)
    assert {k: {"n": v["n"], "source_part": v["source_part"]} for k, v in meta["splits"].items()} == {
        "train": {"n": 4, "source_part": "validation"}, "validation": {"n": 2, "source_part": "validation"},
        "test": {"n": 3, "source_part": "test"}}
    assert 0 < meta["splits"]["train"]["modis_ignored_frac"] < 1          # savanna / snow pixels of the weak layer
    assert meta["bands"] == list(D.BANDS) and len(D.BANDS) == 15 and meta["ignore"] == 255
    assert {int(k): v for k, v in meta["dfc_to_8"].items()} == D.DFC_TO_8
    _check_layout(out, "train", 4, 15, 8, "modis")
    _check_layout(out, "validation", 2, 15, 8, "modis")
    _check_layout(out, "test", 3, 15, 8, None)
    clean = np.load(out / "train_clean.npy")
    weak = np.load(out / "train_modis.npy")
    assert (clean[:, 0, 0] == 255).all()                       # no-data code 0 -> ignore
    assert set(np.unique(clean)) <= set(range(8)) | {255}
    assert set(np.unique(weak)) <= set(range(8)) | {255} and (weak == 255).any()   # savanna / snow -> ignore
    ids_tr = (out / "train_ids.txt").read_text().split()
    ids_va = (out / "validation_ids.txt").read_text().split()
    assert not set(ids_tr) & set(ids_va)
    assert D.main(["stats", "--root", str(out)]) == 0
    st = band_stats(out)
    assert set(st) == {"mean", "std"} and list(st["mean"]) == list(D.BANDS)


@requires_torch
def test_dfc2020_tiles(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _dfc_raw(raw, n_val=4, n_test=2)
    D.main(["build", "--raw", str(raw), "--out", str(out), "--n-val", "1"])
    t = D.DFC2020Tiles(out, "train", ["RED", "VV"], {"label_condition": "modis"}, 255)
    img, clean, noisy = t[0]
    assert img.shape == (2, 8, 8) and clean.shape == (8, 8) and noisy is not None and noisy.shape == (8, 8)
    full = np.load(out / "train_image.npy")[0]
    assert np.allclose(img.numpy(), full[[3, 13]])
    tt = D.DFC2020Tiles(out, "test", list(D.BANDS), {"label_condition": "modis"}, 255)
    assert tt[0][2] is None and tt.label_condition == "clean"
    with pytest.raises(ValueError):
        D.DFC2020Tiles(out, "train", ["RED"], {"label_condition": "nlcd"}, 255)
    with pytest.raises(ValueError):
        D.DFC2020Tiles(out, "train", ["B04"], {}, 255)



def test_dfc2020_public_release_layout(tmp_path):
    """DataPort today: validation in the contest layout, test images only inside DFC_Public_Dataset (season/scene
    layout, 4-band IGBP lc files). The test set is the public complement of the validation patches."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    _dfc_raw(raw, n_val=5, n_test=0)
    import shutil
    shutil.rmtree(raw / "ROIs0000_test", ignore_errors=True)      # n_test=0 wrote nothing there
    rng = np.random.default_rng(1)
    pub = raw / "DFC_Public_Dataset" / "ROIs0000_autumn"
    val_s2 = sorted((raw / "ROIs0000_validation" / "s2_validation").glob("*.tif"))
    # 5 public patches duplicate the validation rasters (scene A), 4 are new (scene B) -> test = 4
    for i, p in enumerate(val_s2):
        import rasterio
        with rasterio.open(p) as f:
            s2 = f.read()
        stem = f"ROIs0000_autumn_{{}}_SceneA_p{i}.tif"
        _tif(pub / "s2_SceneA" / stem.format("s2"), s2)
        _tif(pub / "s1_SceneA" / stem.format("s1"), rng.uniform(-25, 0, s2.shape[1:]).astype(np.float64)[None].repeat(2, 0))
        _tif(pub / "dfc_SceneA" / stem.format("dfc"), rng.choice([1, 2, 4], s2.shape[1:]).astype(np.int32))
        _tif(pub / "lc_SceneA" / stem.format("lc"), rng.integers(1, 18, (4,) + s2.shape[1:]).astype(np.uint8))
    for i in range(4):
        stem = f"ROIs0000_autumn_{{}}_SceneB_p{i}.tif"
        _tif(pub / "s2_SceneB" / stem.format("s2"), rng.integers(0, 10000, (13, 8, 8)).astype(np.uint16))
        _tif(pub / "s1_SceneB" / stem.format("s1"), rng.uniform(-25, 0, (2, 8, 8)).astype(np.float64))
        _tif(pub / "dfc_SceneB" / stem.format("dfc"), rng.choice([1, 2, 4, 5, 6, 7, 9, 10], (8, 8)).astype(np.int32))
        lc = rng.integers(1, 18, (4, 8, 8)).astype(np.uint8)
        lc[0, 0, 0] = 17                                                   # IGBP water -> DFC 10 -> class 7
        _tif(pub / "lc_SceneB" / stem.format("lc"), lc)
    assert D.main(["build", "--raw", str(raw), "--out", str(out), "--n-val", "1"]) == 0
    meta = _meta(out)
    assert meta["splits"]["test"]["n"] == 4 and meta["splits"]["train"]["n"] == 4 and "public_split" in meta["test_source"]
    split = json.loads((raw / "public_split.json").read_text())
    assert split["public_patches"] == 9 and split["test"] == 4 and all("SceneB" in t for t in split["test_patch_ids"])
    assert D.IGBP_TO_DFC[17] == 10 and D.LABEL_LUT[10] == 7
    weak = np.load(out / "train_modis.npy")
    assert set(np.unique(weak)) <= set(range(8)) | {255}                # raw IGBP collapsed to the 8 classes + ignore

# ----------------------------------------------------------------------------- EnviroAtlas


def _ea_raw(raw: Path, tiles_per_city: int = 1, px: int = 8) -> None:
    rng = np.random.default_rng(1)
    for city in (E.TRAIN_CITY, *E.TEST_CITIES):
        d = raw / "enviroatlas_lotp" / city
        for i in range(tiles_per_city):
            stem = f"{city}_tile{i}"
            naip = rng.integers(1, 255, (4, px, px)).astype(np.uint8)
            epa = rng.choice([10, 20, 30, 40, 52, 70, 80, 91, 92], (px, px)).astype(np.uint8)
            nlcd = rng.choice([1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], (px, px)).astype(np.uint8)   # NLCD indices as released
            if i == 0:   # one chip-window of the first tile carries an ignore code in each layer
                epa[0, 0] = 0
                nlcd[px - 1, px - 1] = 2   # index 2 = code 12 perennial ice -> ignore
            _tif(d / f"{stem}_a_naip.tif", naip)
            _tif(d / f"{stem}_h_highres_labels.tif", epa)
            _tif(d / f"{stem}_b_nlcd.tif", nlcd)


def test_enviroatlas_build_and_maps(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _ea_raw(raw, tiles_per_city=2, px=8)        # 2 tiles x 4 chips of 4 px = 8 windows per city; 2 of them invalid
    assert E.main(["build", "--raw", str(raw), "--out", str(out), "--n-train", "4", "--n-val", "2", "--n-test", "6", "--chip", "4"]) == 0
    meta = _meta(out)
    assert meta["classes"] == list(E.CLASS_NAMES) and meta["ignore"] == 255 and meta["bands"] == ["red", "green", "blue", "nir"]
    assert {int(k): v for k, v in meta["epa_to_4"].items()} == E.EPA_TO_4
    assert {int(k): v for k, v in meta["nlcd_to_4"].items()} == E.NLCD_TO_4
    assert meta["splits"]["train"]["n"] == 4 and meta["splits"]["validation"]["n"] == 2
    assert meta["splits"]["test"] == {"n": 6, "cities": list(E.TEST_CITIES), "per_city": [2, 2, 2]}
    for split, n, real in (("train", 4, "nlcd"), ("validation", 2, "nlcd"), ("test", 6, None)):
        img = np.load(out / f"{split}_image.npy")
        assert img.shape[:2] == (n, 4) and img.shape[2] == img.shape[3]
        clean = np.load(out / f"{split}_clean.npy")
        assert set(np.unique(clean)) <= {0, 1, 2, 3}        # ignore windows are never drawn
        assert (out / f"{split}_nlcd.npy").exists() == (real is not None)
    ids_tr = (out / "train_ids.txt").read_text().split()
    ids_va = (out / "validation_ids.txt").read_text().split()
    ids_te = (out / "test_ids.txt").read_text().split()
    assert all(i.startswith(E.TRAIN_CITY) for i in ids_tr + ids_va) and not set(ids_tr) & set(ids_va)
    assert all(not i.startswith(E.TRAIN_CITY) for i in ids_te)
    # the EPA LUT sends 0 to ignore; the NLCD LUT reads the release's class indices 1..16 (index 1 water,
    # index 2 ice -> ignore, index 12 = code 71 grass) and raw codes above 16 the same way
    assert E.EPA_LUT[0] == 255 and E.NLCD_LUT[0] == 255 and E.NLCD_LUT[2] == 255 and E.NLCD_LUT[1] == 0
    assert E.NLCD_LUT[12] == 2 and E.NLCD_LUT[71] == 2 and E.NLCD_LUT[95] == 1
    assert E.EPA_LUT[91] == 1 and E.EPA_LUT[92] == 2 and E.EPA_LUT[20] == 3
    st = band_stats(out)
    assert list(st["mean"]) == ["red", "green", "blue", "nir"]


def test_enviroatlas_default_chip_needs_real_tiles(tmp_path):
    """Without --chip the CLI uses the plan's 256 px chip, which 8 px rasters cannot supply."""
    raw = tmp_path / "raw"
    _ea_raw(raw, tiles_per_city=1, px=8)
    with pytest.raises(ValueError):
        E.main(["build", "--raw", str(raw), "--out", str(tmp_path / "out"), "--n-train", "1", "--n-val", "1", "--n-test", "3"])


@requires_torch
def test_enviroatlas_tiles(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _ea_raw(raw, tiles_per_city=2, px=8)
    E.build_chips(raw, out, counts={"train": 3, "validation": 1, "test": 3}, chip=4)
    t = E.EnviroAtlasTiles(out, "train", ["nir", "red"], {"label_condition": "nlcd"}, 255)
    img, clean, noisy = t[1]
    assert img.shape == (2, 4, 4) and noisy is not None and noisy.shape == clean.shape
    assert np.allclose(img.numpy(), np.load(out / "train_image.npy")[1][[3, 0]])
    assert E.EnviroAtlasTiles(out, "test", list(E.BANDS), {"label_condition": "nlcd"}, 255)[0][2] is None
    assert E.EnviroAtlasTiles(out, "validation", list(E.BANDS), {}, 255)[0][2] is None


# ----------------------------------------------------------------------------- OpenEarthMap


def _oem_raw(raw: Path, chip: int, n_per_split: int = 2) -> None:
    rng = np.random.default_rng(2)
    root = raw / O.SUBDIR
    for split, lst in O.SPLIT_LIST.items():
        lines = []
        for i in range(n_per_split):
            region, name = f"reg{split[0]}", f"{split}_{i}.tif"
            side = 2 * chip
            img = rng.integers(0, 255, (3, side, side)).astype(np.uint8)
            lab = rng.choice(range(1, 9), (side, side)).astype(np.uint8)
            lab[:chip, :chip] = 0           # one tile all unknown -> skipped
            _tif(root / region / "images" / name, img)
            _tif(root / region / "labels" / name, lab)
            lines.append(f"{region}/{name}")
        # a listed xBD image that is absent from the zip, and an odd-sized image, are skipped
        lines.append(f"xbd_{split}/missing_{split}.tif")
        odd = f"reg{split[0]}/odd_{split}.tif"
        _tif(root / f"reg{split[0]}" / "images" / f"odd_{split}.tif", rng.integers(0, 255, (3, chip + 1, chip)).astype(np.uint8))
        _tif(root / f"reg{split[0]}" / "labels" / f"odd_{split}.tif", np.ones((chip + 1, chip), np.uint8))
        lines.append(odd)
        (root / lst).write_text("\n".join(lines) + "\n")


def test_openearthmap_build_and_maps(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _oem_raw(raw, chip=4, n_per_split=5)   # 5 train images: 1 held out for validation (1/5 rule), 4 remain
    meta = O.build_chips(raw, out, counts={"train": 5, "validation": 2, "test": 6}, chip=4)
    assert meta["split_rule"].startswith("official test labels withheld")
    assert meta["classes"] == list(O.CLASS_NAMES) and meta["bands"] == ["red", "green", "blue"] and meta["ignore"] == 255
    assert {int(k): v for k, v in meta["oem_to_8"].items()} == O.OEM_TO_8 and meta["real_conditions"] == []
    # train: 4 of the 5 listed train images x 4 tiles; validation: the held-out train image; test: the 5 official
    # val images (the official test list has no labels)
    for split, n, imgs, wins in (("train", 5, 4, 16), ("validation", 2, 1, 4), ("test", 6, 5, 20)):
        s = meta["splits"][split]
        assert s["n"] == n and s["images_in_source"] == imgs and s["windows"] == wins
        _check_layout(out, split, n, 3, 4, None)
        clean = np.load(out / f"{split}_clean.npy")
        assert set(np.unique(clean)) <= set(range(8)) and not (clean == 255).all(axis=(1, 2)).any()
    with pytest.raises(ValueError):   # more tiles than valid windows
        O.build_chips(raw, tmp_path / "out2", counts={"train": 13, "validation": 1, "test": 1}, chip=4)
    assert O.main(["stats", "--root", str(out)]) == 0
    assert list(band_stats(out)["std"]) == ["red", "green", "blue"]


def test_openearthmap_cli_default_chip_skips_small_images(tmp_path):
    raw = tmp_path / "raw"
    _oem_raw(raw, chip=4)
    with pytest.raises(ValueError):   # 8 px images are not multiples of 512: no windows
        O.main(["build", "--raw", str(raw), "--out", str(tmp_path / "out"), "--n-train", "1", "--n-val", "1", "--n-test", "1"])


@requires_torch
def test_openearthmap_tiles(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _oem_raw(raw, chip=4, n_per_split=5)
    O.build_chips(raw, out, counts={"train": 2, "validation": 1, "test": 2}, chip=4)
    t = O.OpenEarthMapTiles(out, "train", ["blue"], {}, 255)
    img, clean, noisy = t[0]
    assert img.shape == (1, 4, 4) and clean.shape == (4, 4) and noisy is None
    assert np.allclose(img.numpy(), np.load(out / "train_image.npy")[0][[2]])
    with pytest.raises(ValueError):   # no real layer exists for this dataset
        O.OpenEarthMapTiles(out, "train", ["blue"], {"label_condition": "nlcd"}, 255)
