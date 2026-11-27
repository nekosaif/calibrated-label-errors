"""resnet50_ssl4eo (stretch block S4): config resolution and the channel-selection first-conv adaptation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from harness_helpers import ROOT, make_job, requires_torch

from geocv.config import ConfigError, Job, config_hash, load_yaml, resolve

S2 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
MAPS = {
    "burn_scars": (["B02", "B03", "B04", "B8A", "B11", "B12"], ["B2", "B3", "B4", "B8A", "B11", "B12"]),
    "flair2": (["red", "green", "blue", "nir", "elevation"], ["B4", "B3", "B2", "B8", None]),
    "sen1floods11": (None, S2),
}


def _resolve(model: str, dataset: str, **ov):
    return resolve(Job.from_dict(make_job(model, dataset, **ov)), ROOT, require_artefacts=False)


@pytest.mark.parametrize("dataset", sorted(MAPS))
def test_config_resolves_with_channel_map(dataset):
    cfg = _resolve("resnet50_ssl4eo", dataset)
    bands, src = MAPS[dataset]
    if bands is not None:
        assert cfg.model.bands == bands
    assert cfg.model.in_chans == len(cfg.model.bands) == len(src)
    ia = cfg.model.input_adaptation
    assert ia["scheme"] == "select_pretrained_channels" and ia["pretrained_bands"] == S2
    assert ia["from_pretrained"] == src
    assert cfg.model.encoder.pretrained_weights["enum"] == "ResNet50_Weights.SENTINEL2_ALL_MOCO"
    assert cfg.model.normalisation.scheme == "dataset_zscore"
    assert cfg.model.decoder == _resolve("resnet50", "burn_scars").model.decoder


def test_same_band_set_as_resnet50_on_core_datasets():
    for d in ("burn_scars", "flair2"):
        assert _resolve("resnet50_ssl4eo", d).model.bands == _resolve("resnet50", d).model.bands


def test_gb2_ssl4eo_moco_lr_batch():
    """GB-2 HPO values of ssl4eos12_resnet50_sentinel2_all_moco (results/geobench2/main_full_ft.csv)."""
    b = _resolve("resnet50_ssl4eo", "burn_scars").train
    f = _resolve("resnet50_ssl4eo", "flair2").train
    assert (b.lr, b.batch_size) == (pytest.approx(9.76507874703116e-05, rel=1e-12), 8)
    assert (f.lr, f.batch_size) == (pytest.approx(4.035736319701443e-05, rel=1e-12), 16)
    csv = ROOT / "results" / "geobench2" / "main_full_ft.csv"
    if csv.exists():
        import csv as _csv

        rows = [r for r in _csv.DictReader(open(csv)) if r["backbone"] == "ssl4eos12_resnet50_sentinel2_all_moco"]
        for ds, t in (("burn_scars", b), ("flair2", f)):
            got = {(float(r["lr"]), int(r["batch_size"])) for r in rows if r["dataset"] == ds}
            assert got == {(t.lr, t.batch_size)}


def test_rgb_override_and_random_init_are_rejected():
    with pytest.raises(ConfigError):
        _resolve("resnet50_ssl4eo", "burn_scars", bands="rgb")
    with pytest.raises(ConfigError):
        _resolve("resnet50_ssl4eo", "burn_scars", init="random")


def test_existing_config_hashes_untouched():
    """Adding S4 must not move any existing job: the dataset YAMLs (config_hash inputs) are unchanged."""
    res = ROOT / "fleet" / "queues" / "grid.jsonl.resolutions.json"
    if not res.exists():
        pytest.skip("no bound queue file")
    table = json.loads(res.read_text()).get("config_hash")
    if not isinstance(table, dict):
        pytest.skip("queue file has no per-pair config hash table")
    for key, sha in table.items():
        if key.startswith("resnet50_ssl4eo/"):
            continue
        assert config_hash(ROOT, *key.split("/")) == sha, key


def test_bad_channel_maps_are_rejected(tmp_path):
    import shutil

    import yaml

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    p = tmp_path / "configs" / "models" / "resnet50_ssl4eo.yaml"
    y = load_yaml(p)
    y["input_adaptation"]["by_dataset"]["burn_scars"]["from_pretrained"] = ["B2", "B2", "B4", "B8A", "B11", "B12"]
    p.write_text(yaml.safe_dump(y))
    with pytest.raises(ConfigError, match="repeats"):
        resolve(Job.from_dict(make_job("resnet50_ssl4eo", "burn_scars")), tmp_path, require_artefacts=False)
    y["input_adaptation"]["by_dataset"]["burn_scars"]["from_pretrained"] = ["B2", "B3", "B4", "B8A", "B11", "B13"]
    p.write_text(yaml.safe_dump(y))
    with pytest.raises(ConfigError, match="not in pretrained_bands"):
        resolve(Job.from_dict(make_job("resnet50_ssl4eo", "burn_scars")), tmp_path, require_artefacts=False)


# ----------------------------------------------------------------------------- first conv (torch)


def _fake_checkpoint(seed: int = 0):
    """A 13-band ResNet-50 state dict shaped like the torchgeo SSL4EO checkpoint (no download)."""
    import timm
    import torch

    torch.manual_seed(seed)
    ref = timm.create_model("resnet50", pretrained=False, in_chans=13)
    return {k: v.clone() for k, v in ref.state_dict().items()}


@requires_torch
@pytest.mark.parametrize("dataset", ["burn_scars", "flair2", "sen1floods11"])
def test_selected_conv_slices_equal_pretrained(dataset):
    import timm
    import torch

    from geocv.models.encoders import load_selected_pretrained

    cfg = _resolve("resnet50_ssl4eo", dataset)
    sd = _fake_checkpoint()
    torch.manual_seed(123)
    model = timm.create_model("resnet50", pretrained=False, features_only=True, out_indices=[1, 2, 3, 4],
                              in_chans=cfg.model.in_chans)
    fresh = model.state_dict()["conv1.weight"].clone()
    load_selected_pretrained(model, cfg.model, sd)
    w = model.state_dict()["conv1.weight"]
    src = cfg.model.input_adaptation["from_pretrained"]
    for i, band in enumerate(src):
        if band is None:   # FLAIR-2 elevation: the model's own random init, not a pretrained slice
            assert torch.equal(w[:, i], fresh[:, i])
            assert not any(torch.allclose(w[:, i], sd["conv1.weight"][:, k]) for k in range(13))
        else:
            assert torch.equal(w[:, i], sd["conv1.weight"][:, S2.index(band)]), (dataset, band)
    # every other tensor is the checkpoint's, unchanged
    own = model.state_dict()
    for k, v in sd.items():
        if k.startswith("fc.") or k == "conv1.weight":
            continue
        assert torch.equal(own[k], v), k


@requires_torch
def test_flair_mapping_is_rgbn_to_s2_b4_b3_b2_b8():
    import timm

    from geocv.models.encoders import load_selected_pretrained

    cfg = _resolve("resnet50_ssl4eo", "flair2")
    sd = _fake_checkpoint(1)
    model = timm.create_model("resnet50", pretrained=False, features_only=True, out_indices=[1, 2, 3, 4], in_chans=5)
    load_selected_pretrained(model, cfg.model, sd)
    w = model.state_dict()["conv1.weight"]
    pre = sd["conv1.weight"]
    assert (w[:, 0] == pre[:, 3]).all() and (w[:, 1] == pre[:, 2]).all()     # red <- B4, green <- B3
    assert (w[:, 2] == pre[:, 1]).all() and (w[:, 3] == pre[:, 7]).all()     # blue <- B2, nir <- B8


@requires_torch
def test_select_first_conv_shape_errors():
    import torch

    from geocv.models.encoders import select_first_conv

    with pytest.raises(ValueError):
        select_first_conv(torch.zeros(64, 12, 7, 7), torch.zeros(64, 6, 7, 7), S2, ["B2"] * 6)
    with pytest.raises(ValueError):
        select_first_conv(torch.zeros(64, 13, 7, 7), torch.zeros(64, 5, 7, 7), S2, ["B2", "B3", "B4", "B8A", "B11", "B12"])


WEIGHTS = Path(os.environ.get("TORCH_HOME", str(Path.home() / "hf" / "torch"))) / "hub" / "checkpoints" / \
    "resnet50_sentinel2_all_moco-df8b932e.pth"


@requires_torch
@pytest.mark.skipif(not WEIGHTS.exists(), reason="SSL4EO MoCo checkpoint not in TORCH_HOME")
def test_real_checkpoint_builds_and_matches(monkeypatch):
    import torch

    from geocv.models import build_model

    monkeypatch.setenv("TORCH_HOME", str(WEIGHTS.parents[2]))
    cfg = _resolve("resnet50_ssl4eo", "burn_scars")
    model = build_model(cfg)
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    w = model.encoder.raw.state_dict()["conv1.weight"]
    for i, band in enumerate(cfg.model.input_adaptation["from_pretrained"]):
        assert torch.equal(w[:, i], sd["conv1.weight"][:, S2.index(band)])
    assert torch.equal(model.encoder.raw.state_dict()["layer4.2.conv3.weight"], sd["layer4.2.conv3.weight"])
    y = model(torch.randn(1, 6, 64, 64))
    assert y.shape == (1, 2, 64, 64)
