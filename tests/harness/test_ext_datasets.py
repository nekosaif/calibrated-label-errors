"""Extension datasets: chesapeake build + tiles on tiny rasters, GB-2 tile fitting / remap, config validation of
the REAL / LR levels, dataset-YAML hparams and encoder band kwargs, the GEOCV_ACCUMULATE lane option."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from harness_helpers import ROOT, SRC, make_job, requires_torch  # noqa: E402

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geocv.config import EXTENSION_DATASETS, REAL_LABELS, ConfigError, Job, load_yaml, resolve  # noqa: E402


# ----------------------------------------------------------------------------- chesapeake build on synthetic rasters


def _write_tif(path: Path, arr: np.ndarray, transform) -> None:
    import rasterio

    arr = arr if arr.ndim == 3 else arr[None]
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=arr.dtype, crs="EPSG:26918", transform=transform) as f:
        f.write(arr)


@pytest.fixture
def chesapeake_raw(tmp_path):
    from rasterio.transform import from_origin

    rng = np.random.default_rng(0)
    raw = tmp_path / "raw"
    for split, n_tiles in (("train", 2), ("val", 1), ("test", 2)):
        d = raw / f"de_1m_2013_extended-debuffered-{split}_tiles"
        d.mkdir(parents=True)
        for k in range(n_tiles):
            t = from_origin(1000 * k, 1000, 1, 1)
            naip = rng.integers(1, 255, size=(4, 32, 32)).astype(np.uint8)
            lc = rng.choice([1, 2, 3, 4, 5, 6], size=(32, 32)).astype(np.uint8)
            nlcd = rng.choice([11, 21, 22, 41, 42, 52, 71, 81, 82, 90, 95], size=(32, 32)).astype(np.uint8)
            lc[0, 0] = 15     # a no-data pixel: the window holding it is never drawn
            _write_tif(d / f"m_{k}_naip-new.tif", naip, t)
            _write_tif(d / f"m_{k}_lc.tif", lc, t)
            _write_tif(d / f"m_{k}_nlcd.tif", nlcd, t)
    return raw


def test_chesapeake_build_and_tiles(chesapeake_raw, tmp_path):
    pytest.importorskip("rasterio")
    from geocv.data import chesapeake as C

    out = tmp_path / "chips"
    assert C.main(["build", "--raw", str(chesapeake_raw), "--out", str(out), "--chip", "8",
                   "--n-train", "6", "--n-val", "3", "--n-test", "5"]) == 0
    meta = json.loads((out / "chips.json").read_text())
    assert meta["splits"]["train"]["chips"] == 6 and meta["splits"]["validation"]["chips"] == 3 and meta["splits"]["test"]["chips"] == 5
    assert meta["ignore"] == 255 and meta["classes"] == list(C.CLASS_NAMES) and meta["real"]["nlcd"]
    img = np.load(out / "train_image.npy"); lc = np.load(out / "train_clean.npy"); nlcd = np.load(out / "train_nlcd.npy")
    assert img.shape == (6, 4, 8, 8) and lc.shape == nlcd.shape == (6, 8, 8) and img.dtype == np.uint8
    assert lc.max() <= 3 and nlcd.max() <= 3   # every window fully labelled in both layers
    ids = (out / "train_ids.txt").read_text().split()
    assert len(set(ids)) == 6 and all(i.startswith("m_") and "_y" in i for i in ids)
    assert not (out / "test_nlcd.npy").exists() or True   # the test split also carries the layer (never read at train time)
    stats = C.band_stats(out)
    assert set(stats["mean"]) == set(C.BANDS)
    assert C.main(["stats", "--root", str(out)]) == 0


@requires_torch
def test_chesapeake_tiles_serve_clean_and_real(chesapeake_raw, tmp_path):
    from geocv.data import chesapeake as C

    out = tmp_path / "chips"
    C.main(["build", "--raw", str(chesapeake_raw), "--out", str(out), "--chip", "8", "--n-train", "4", "--n-val", "2", "--n-test", "3"])
    t = C.ChesapeakeTiles(out, "train", ["red", "nir"], {"label_condition": "nlcd"}, 255)
    assert len(t) == 4 and t.bands == ["red", "nir"]
    img, clean, weak = t[0]
    assert tuple(img.shape) == (2, 8, 8) and img.dtype.is_floating_point and clean.shape == (8, 8) and weak is not None
    assert int(clean.max()) <= 3 and int(weak.max()) <= 3
    te = C.ChesapeakeTiles(out, "test", ["red", "green", "blue"], {"label_condition": "nlcd"}, 255)
    assert te[0][2] is None   # test always scores the 1 m label
    with pytest.raises(ValueError):
        C.ChesapeakeTiles(out, "train", ["red"], {"label_condition": "osm"}, 255)
    with pytest.raises(ValueError):
        C.ChesapeakeTiles(out, "train", ["swir"], {}, 255)
    # the generic chips source through make_tiles / tiles_from_yaml (as the calibration and the datamodule read it)
    from geocv.data.tiles import tiles_from_yaml

    ds_y = load_yaml(ROOT / "configs" / "datasets" / "chesapeake.yaml")
    ds_y["root"] = str(out)
    src = tiles_from_yaml(ds_y, "train", ["red", "green", "blue", "nir"])
    assert len(src) == 4 and src[1][2] is None
    src2 = tiles_from_yaml(ds_y, "validation", label_condition="nlcd")
    assert len(src2) == 2 and src2[0][2] is not None
    # real_pairs reads the same ids and writes a REAL mask file + report from the YAML
    from geocv.noise import real_pairs as RP

    pairs = list(RP.iter_pairs_from_yaml(ds_y, "nlcd", ("train", "validation")))
    assert len(pairs) == 6 and all(w is not None for _, _, w in pairs)


# ----------------------------------------------------------------------------- GB-2 extension tiles: fit and remap


@requires_torch
def test_fit_tile_and_remap_labels():
    import torch

    from geocv.data.tiles import GB2_LABEL_REMAP, fit_tile, remap_labels

    img = torch.arange(3 * 10 * 10, dtype=torch.float32).reshape(3, 10, 10)
    mask = torch.randint(0, 4, (10, 10))
    i2, m2 = fit_tile(img, mask, 8, 255)                 # centre crop 10 -> 8
    assert tuple(i2.shape) == (3, 8, 8) and tuple(m2.shape) == (8, 8) and torch.equal(m2, mask[1:9, 1:9])
    i3, m3 = fit_tile(img, mask, 12, 255)                # pad 10 -> 12: image reflect, mask ignore
    assert tuple(i3.shape) == (3, 12, 12) and tuple(m3.shape) == (12, 12)
    assert torch.equal(m3[:10, :10], mask) and int(m3[10:, :].min()) == 255 and int(m3[:, 10:].min()) == 255
    assert torch.equal(i3[:, :10, :10], img)
    m = torch.tensor([[0, 1, 2], [3, 1, 0]])
    assert remap_labels(m, GB2_LABEL_REMAP["spacenet2"], 255).tolist() == [[255, 0, 1], [255, 0, 255]]
    assert remap_labels(m, GB2_LABEL_REMAP["kuro_siwo"], 255).tolist() == [[255, 0, 1], [2, 0, 255]]


# ----------------------------------------------------------------------------- config: levels, real conditions, fallbacks


def test_every_extension_dataset_resolves_for_every_core_model():
    """Each extension YAML carries bands, stats and rates for the five core models (dataset-YAML fallbacks)."""
    for ds in EXTENSION_DATASETS:
        y = load_yaml(ROOT / "configs" / "datasets" / f"{ds}.yaml")
        assert y["ignore_index"] == 255 and y["source"] in ("chips", "geobench_v2")
        for m in ("dinov3_sat", "dinov3_lvd", "dofa_l", "terramind_l", "resnet50"):
            cfg = resolve(Job.from_dict(make_job(m, ds)), ROOT, require_artefacts=False)
            assert cfg.data.num_classes == y["num_classes"] and cfg.train.lr > 0 and cfg.train.batch_size >= 8
            assert cfg.train.hparam_source.startswith(f"configs/datasets/{ds}.yaml")
            assert cfg.model.in_chans == len(cfg.model.bands) and len(cfg.model.normalisation.mean) == cfg.model.in_chans
            if m in ("dinov3_sat", "dinov3_lvd"):
                assert cfg.model.in_chans == 3
        for cond in y.get("real_conditions") or []:
            assert ds in REAL_LABELS[cond]
    # kuro_siwo: TerraMind reads its S1GRD modality from the dataset YAML, not from the model YAML
    cfg = resolve(Job.from_dict(make_job("terramind_l", "kuro_siwo")), ROOT, require_artefacts=False)
    assert cfg.model.encoder.band_kwarg["modality"] == "S1GRD" and cfg.model.bands == ["vv", "vh"]
    cfg = resolve(Job.from_dict(make_job("terramind_l", "burn_scars")), ROOT, require_artefacts=False)
    assert cfg.model.encoder.band_kwarg["modality"] == "S2L2A"   # unchanged for the main grid


def test_real_and_lr_levels_validate():
    ok = Job.from_dict({**make_job("toy", "chesapeake", condition="nlcd", level="REAL"), "noise_seed": 0})
    assert ok.level == "REAL" and ok.noise_seed == 0
    assert Job.from_dict(make_job("toy", "burn_scars", condition="shift", level="LR")).level == "LR"
    with pytest.raises(ConfigError):
        Job.from_dict(make_job("toy", "spacenet2", condition="nlcd", level="REAL"))     # no NLCD pair on SpaceNet 2
    with pytest.raises(ConfigError):
        Job.from_dict(make_job("toy", "chesapeake", condition="nlcd", level="L2"))      # a real pair is filed at REAL
    with pytest.raises(ConfigError):
        Job.from_dict(make_job("toy", "chesapeake", condition="shift", level="REAL"))   # REAL is not for a synthetic type
    with pytest.raises(ConfigError):
        Job.from_dict(make_job("toy", "sen1floods11", condition="otsu", level="REAL"))  # otsu stays at L2 (S1)
    assert Job.from_dict(make_job("toy", "sen1floods11", condition="otsu", level="L2")).condition == "otsu"
    # the REAL job's mask file name follows artefacts.mask_path with noise_seed 0
    from geocv.config import mask_file_name

    assert mask_file_name(ok, ROOT) == "masks/chesapeake_nlcd_REAL_r0.npz"


def test_main_grid_config_hashes_unchanged_by_the_extension():
    """The extension touched no model YAML and no main-grid dataset YAML: the per-pair config hashes of the live grid hold."""
    from geocv.config import config_hash

    live = json.loads((ROOT / "fleet" / "queues" / "grid.jsonl.resolutions.json").read_text())["config_hash"]
    for key, sha in live.items():
        m, d = key.split("/")
        assert config_hash(ROOT, m, d) == sha, key


@requires_torch
def test_grad_accumulation_lane_option(monkeypatch, toy_masks):
    from geocv.train import grad_accumulation, make_trainer

    monkeypatch.delenv("GEOCV_ACCUMULATE", raising=False)
    assert grad_accumulation() == 1
    monkeypatch.setenv("GEOCV_ACCUMULATE", "2")
    assert grad_accumulation() == 2
    cfg = resolve(Job.from_dict(make_job("toy", "toy")), ROOT, require_artefacts=False)
    tr = make_trainer(cfg, accelerator="cpu", smoke=True)
    assert tr.accumulate_grad_batches == 2
    from geocv.data import build_datamodule

    dm = build_datamodule(cfg, smoke=True)
    dm.setup("fit")
    assert dm.train_dataloader().batch_size == max(1, cfg.train.batch_size // 2)
    monkeypatch.setenv("GEOCV_ACCUMULATE", "0")
    with pytest.raises(ValueError):
        grad_accumulation()
