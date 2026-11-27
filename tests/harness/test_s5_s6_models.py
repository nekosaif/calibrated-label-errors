"""vitl_random (stretch block S5) and dinov3_convnext_l (S6), both added later: config resolution, the
random-init guard, the contiguous depthwise-conv input and (when cached) the real ConvNeXt checkpoint."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from harness_helpers import ROOT, make_job, requires_torch

from geocv.config import ConfigError, Job, resolve

RGB = {"burn_scars": ["B04", "B03", "B02"], "flair2": ["red", "green", "blue"]}


def _resolve(model: str, dataset: str, **ov):
    return resolve(Job.from_dict(make_job(model, dataset, **ov)), ROOT, require_artefacts=False)


@pytest.mark.parametrize("dataset", sorted(RGB))
def test_vitl_random_is_the_dinov3_architecture_with_random_init(dataset):
    v = _resolve("vitl_random", dataset, init="random")
    s = _resolve("dinov3_sat", dataset)
    assert v.model.bands == RGB[dataset] and v.model.in_chans == 3 and v.model.init == "random"
    assert v.model.encoder.id == "vit_large_patch16_dinov3"          # architecture only, no pretrained tag
    for f in ("kwargs", "embed_dims", "pyramid", "feature_format", "band_kwarg", "fixed_rgb"):
        assert getattr(v.model.encoder, f) == getattr(s.model.encoder, f), f
    assert v.model.decoder == s.model.decoder and v.data.crop_size == s.data.crop_size == 224
    assert v.model.normalisation.scheme == "dataset_zscore" and s.model.normalisation.scheme == "checkpoint_native"
    # base lr/batch = dinov3_sat's C4 values; the S5lr arms scale them by x1 / x3 / x10
    assert (v.train.base_lr, v.train.batch_size) == (s.train.base_lr, s.train.batch_size)
    assert _resolve("vitl_random", dataset, init="random", lr_mult=10.0).train.lr == pytest.approx(10 * s.train.base_lr)


def test_vitl_random_refuses_pretrained_init():
    with pytest.raises(ConfigError, match="random-init only"):
        _resolve("vitl_random", "burn_scars")
    with pytest.raises(ConfigError):
        _resolve("vitl_random", "burn_scars", init="random", frozen_encoder=True)


@pytest.mark.parametrize("dataset", sorted(RGB))
def test_convnext_config(dataset):
    c = _resolve("dinov3_convnext_l", dataset)
    lvd = _resolve("dinov3_lvd", dataset)
    assert c.model.bands == RGB[dataset] and c.model.in_chans == 3
    assert c.model.encoder.id == "convnext_large.dinov3_lvd1689m"
    assert c.model.encoder.kwargs["out_indices"] == [0, 1, 2, 3]
    assert c.model.encoder.embed_dims == [192, 384, 768, 1536] and c.model.encoder.pyramid == "none"
    assert c.model.encoder.contiguous_dwconv is True
    assert c.model.normalisation.scheme == lvd.model.normalisation.scheme == "checkpoint_native"
    assert (c.model.normalisation.mean, c.model.normalisation.std) == (lvd.model.normalisation.mean, lvd.model.normalisation.std)
    assert c.model.decoder == lvd.model.decoder
    with pytest.raises(ConfigError):
        _resolve("dinov3_convnext_l", dataset, init="random")


def test_convnext_gb2_lr_batch():
    """GB-2 HPO values of dinov3_convnext_large (results/geobench2/main_full_ft.csv, unrounded)."""
    b = _resolve("dinov3_convnext_l", "burn_scars").train
    f = _resolve("dinov3_convnext_l", "flair2").train
    assert (b.lr, b.batch_size) == (pytest.approx(1.8652171661766186e-05, rel=1e-12), 32)
    assert (f.lr, f.batch_size) == (pytest.approx(8.481730635655304e-06, rel=1e-12), 8)
    path = ROOT / "results" / "geobench2" / "main_full_ft.csv"
    if path.exists():
        rows = [r for r in csv.DictReader(open(path)) if r["backbone"] == "dinov3_convnext_large"]
        for ds, t in (("burn_scars", b), ("flair2", f)):
            assert {(float(r["lr"]), int(r["batch_size"])) for r in rows if r["dataset"] == ds} == {(t.lr, t.batch_size)}


def test_other_models_do_not_get_the_dwconv_hook():
    for m in ("dinov3_sat", "dinov3_lvd", "resnet50", "vitl_random"):
        kw = {"init": "random"} if m == "vitl_random" else {}
        assert _resolve(m, "burn_scars", **kw).model.encoder.contiguous_dwconv is False


@requires_torch
def test_dwconv_hook_gives_contiguous_input_and_same_output():
    import torch
    from torch import nn

    from geocv.models.encoders import make_dwconv_inputs_contiguous

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.Conv2d(8, 8, 7, padding=3, groups=8))
    x = torch.randn(2, 8, 12, 12).contiguous(memory_format=torch.channels_last)
    ref = net(x)
    seen = []
    assert make_dwconv_inputs_contiguous(net) == 1                      # only the grouped conv
    net[1].register_forward_pre_hook(lambda m, a: seen.append(a[0].is_contiguous()))   # runs after the fix-up hook
    out = net(x)
    assert torch.allclose(out, ref, atol=1e-6) and seen == [True]


@requires_torch
def test_vitl_random_builds_without_download():
    import timm
    import torch

    from geocv.models import build_model

    cfg = _resolve("vitl_random", "burn_scars", init="random")
    model = build_model(cfg)
    ref = timm.create_model("vit_large_patch16_dinov3.sat493m", pretrained=False, **cfg.model.encoder.kwargs)
    own = model.encoder.raw.state_dict()
    assert {k: tuple(v.shape) for k, v in own.items()} == {k: tuple(v.shape) for k, v in ref.state_dict().items()}
    with torch.no_grad():
        y = model(torch.randn(1, 3, 224, 224))
    assert y.shape == (1, 2, 224, 224)


HF_HOME = Path(os.environ.get("HF_HOME", str(Path.home() / "hf")))
CNX = HF_HOME / "hub" / "models--timm--convnext_large.dinov3_lvd1689m"


@requires_torch
@pytest.mark.skipif(not CNX.exists(), reason="timm/convnext_large.dinov3_lvd1689m not in HF_HOME")
def test_real_convnext_checkpoint_builds(monkeypatch):
    import torch

    from geocv.models import build_model

    monkeypatch.setenv("HF_HOME", str(HF_HOME))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = _resolve("dinov3_convnext_l", "flair2")
    model = build_model(cfg)
    feats = model.encoder.backbone_features(torch.randn(1, 3, 64, 64).contiguous(memory_format=torch.channels_last))
    assert [f.shape[1] for f in feats] == [192, 384, 768, 1536] and [f.shape[-1] for f in feats] == [16, 8, 4, 2]
    with torch.no_grad():
        assert model(torch.randn(1, 3, 64, 64)).shape[-2:] == (64, 64)
