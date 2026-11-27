"""geocv.noise.real_pairs on tiny synthetic rasters: pair metrics, packing as a REAL mask file, alignment helpers, LR level."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytest.importorskip("scipy")

from geocv.noise import real_pairs as RP  # noqa: E402
from geocv.noise.pack import PackedMasks  # noqa: E402


def _pairs(n: int = 4, h: int = 32, ignore: int = 255):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        clean = rng.integers(0, 3, size=(h, h)).astype(np.uint8)
        clean[:2, :] = ignore
        weak = clean.copy()
        flip = rng.random((h, h)) < 0.2
        weak[flip] = (weak[flip] + 1) % 3
        weak[:2, :] = ignore
        out.append((f"t{i}", clean, weak))
    return out


def test_measure_pair_metrics_and_ignore():
    pairs = _pairs()
    rep, masks = RP.measure_pair(pairs, dataset="toy", condition="nlcd", n_classes=3, ignore_index=255)
    assert rep.n_tiles == 4 and rep.n_dropped == 0 and set(masks) == {"t0", "t1", "t2", "t3"}
    assert 0.0 < rep.label_miou < 1.0 and 0.1 < rep.flip_rate < 0.3
    assert set(rep.per_class_iou) == {0, 1, 2} and rep.boundary_d_px >= 1
    assert np.array(rep.confusion).shape == (3, 3) and np.array(rep.confusion).sum() == 4 * 30 * 32
    # ignore rows never count: changing them changes nothing
    alt = [(t, c, np.where(c == 255, 1, w)) for t, c, w in pairs]
    rep2, _ = RP.measure_pair(alt, dataset="toy", condition="nlcd", n_classes=3, ignore_index=255)
    assert rep2.label_miou == rep.label_miou and rep2.flip_rate == rep.flip_rate
    # a tile without a weak layer or with an all-ignore weak layer is dropped, not scored
    pairs2 = pairs + [("t9", pairs[0][1], None), ("t8", pairs[0][1], np.full_like(pairs[0][1], 255))]
    rep3, masks3 = RP.measure_pair(pairs2, dataset="toy", condition="nlcd", n_classes=3, ignore_index=255)
    assert rep3.n_tiles == 4 and rep3.n_dropped == 2 and "t9" not in masks3 and "t8" not in masks3
    # identical labels: mIoU 1, flip 0
    same = [(t, c, c.copy()) for t, c, _ in pairs]
    rep4, _ = RP.measure_pair(same, dataset="toy", condition="nlcd", n_classes=3, ignore_index=255)
    assert rep4.label_miou == 1.0 and rep4.flip_rate == 0.0 and rep4.boundary_miou_drop == 0.0


def test_write_real_pair_packs_a_real_level_mask_file(tmp_path):
    pairs = _pairs()
    rep, masks = RP.measure_pair(pairs, dataset="toy", condition="nlcd", n_classes=3, ignore_index=255)
    clean = {t: c for t, c, _ in pairs}
    hashes = tmp_path / "hashes.txt"
    report = tmp_path / "real_toy_nlcd.json"
    path, sha = RP.write_real_pair(masks, clean, rep, out_dir=tmp_path / "masks", hashes_path=hashes, report_path=report,
                                   source="unit test")
    pm = PackedMasks.open(path)
    h = pm.header
    assert (h["dataset"], h["type"], h["level"], h["noise_seed"], h["knob"]) == ("toy", "nlcd", "REAL", 0, None)
    assert h["ignore_index"] == 255 and h["params"]["source"] == "unit test" and pm.verify()
    assert np.array_equal(pm.get("t1"), masks["t1"]) and set(pm.tile_ids) == set(masks)
    link = tmp_path / "masks" / "toy_nlcd_REAL_r0.npz"
    assert link.is_symlink() and link.resolve() == path.resolve()
    # served and fetched by file sha (the server's masks/<sha>.npz route), like every calibrated mask
    from geocv.noise.pack import file_sha256
    assert path.name == f"{sha}.npz" and file_sha256(path) == sha
    assert sorted(p.name for p in (tmp_path / "masks").iterdir()) == sorted([path.name, link.name])
    line = hashes.read_text().strip().split("\n")[-1]
    assert line.startswith(sha) and line.endswith("masks/toy_nlcd_REAL_r0.npz")
    doc = json.loads(report.read_text())
    assert doc["level"] == "REAL" and doc["mask_sha"] == h["mask_sha"] and doc["file_sha256"] == sha
    assert doc["label_miou"] == rep.label_miou and doc["grid_name"] == "masks/toy_nlcd_REAL_r0.npz"
    # the harness resolves this file by its header: dataset / type / level / noise_seed of a REAL job
    from geocv.config import ConfigError, Job, check_mask_header

    job = Job.from_dict({"job_id": "d1-x", "model": "toy", "dataset": "chesapeake", "condition": "nlcd", "level": "REAL",
                         "seed": 3, "noise_seed": 0, "overrides": {}})
    with pytest.raises(ConfigError):
        check_mask_header(path, job)   # header dataset 'toy' != job dataset 'chesapeake'
    rep_c, masks_c = RP.measure_pair(pairs, dataset="chesapeake", condition="nlcd", n_classes=3, ignore_index=255)
    path_c, _ = RP.write_real_pair(masks_c, clean, rep_c, out_dir=tmp_path / "m2", hashes_path=None, report_path=None)
    assert check_mask_header(path_c, job)["level"] == "REAL"


def test_rasterize_align_and_remap():
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from shapely.geometry import box

    t = from_origin(0, 32, 1, 1)
    r = RP.rasterize([(box(2, 2, 10, 10).__geo_interface__, 1), (box(20, 20, 30, 30).__geo_interface__, 2)], t, (32, 32))
    assert r.dtype == np.uint8 and r[25, 5] == 1 and r[5, 25] == 2 and r[0, 0] == 255   # row 0 is y = 32 (north up)
    assert (r == 1).sum() == 64 and (r == 2).sum() == 100
    # align: the same grid gives the same array; a grid shifted 8 m west moves the values east and fills nodata
    same = RP.align_raster(r, t, "EPSG:32633", t, "EPSG:32633", (32, 32))
    assert np.array_equal(same, r)
    t2 = from_origin(-8, 32, 1, 1)
    moved = RP.align_raster(r, t, "EPSG:32633", t2, "EPSG:32633", (32, 32))
    assert moved[25, 5 + 8] == 1 and moved[:, :8].max() == 255 and (moved == 1).sum() == 64
    assert np.array_equal(RP.remap(np.array([[11, 41, 99]], np.uint8), {11: 0, 41: 1}), np.array([[0, 1, 255]], np.uint8))


def test_lr_level_median_rule(tmp_path):
    reps = [{"dataset": "chesapeake", "condition": "nlcd", "label_miou": 0.52, "flip_rate": 0.3},
            {"dataset": "dfc2020", "condition": "modis", "label_miou": 0.40, "flip_rate": 0.5}]
    doc = RP.lr_level(reps, otsu_miou=0.691)
    assert doc["level"] == "LR" and doc["n_pairs"] == 3 and doc["target_miou"] == 0.52
    doc2 = RP.lr_level(reps, otsu_miou=None)
    assert doc2["target_miou"] == pytest.approx(0.46) and doc2["n_pairs"] == 2
    with pytest.raises(ValueError):
        RP.lr_level([], otsu_miou=None)
    from geocv.noise.calibrate import lr_target

    assert lr_target(tmp_path / "missing.json") == 0.55
    (tmp_path / "lr.json").write_text(json.dumps(doc))
    assert lr_target(tmp_path / "lr.json") == 0.52
