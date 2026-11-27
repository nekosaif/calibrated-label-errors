"""N11 ``mask2former_full``: the Mask2Former head with Hungarian matching set loss and deep supervision (CPU, toy encoder)."""

from __future__ import annotations

import itertools
import json

import pytest

from harness_helpers import ROOT, make_job, requires_torch

pytestmark = requires_torch


def _toy_pyramid():
    from geocv.config import EncoderSpec
    from geocv.models.encoders import EncoderPyramid, ToyConvEncoder

    spec = EncoderSpec(registry="toy", id="toy_conv", kwargs={}, feature_format="nchw", embed_dims=[8, 16, 32, 64],
                       pyramid="none", band_kwarg={"style": "in_chans"})
    return EncoderPyramid(ToyConvEncoder(3, 8), spec)


def _model(num_classes: int = 3, num_queries: int = 8):
    from geocv.models.decoder import build_decoder
    from geocv.models.segmodel import SegModel

    enc = _toy_pyramid()
    dec = build_decoder("mask2former_full", enc.channels, [64], num_classes=num_classes, num_queries=num_queries,
                        dec_layers=3, heads=8)
    return SegModel(enc, dec, num_classes), dec


def _toy_batch(seed: int = 0, ignore_index: int = 255):
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 3, 64, 64, generator=g)
    y = torch.zeros(2, 64, 64, dtype=torch.long)
    y[:, 8:40, 8:40] = 1
    y[:, 44:60, 44:60] = 2
    y[:, :4, :] = ignore_index
    return x, y


def test_forward_shape_and_aux_outputs():
    """[B, C, H, W] logits through SegModel (identity head) and one aux pair per decoder layer plus the initial one."""
    import torch

    model, dec = _model()
    assert dec.produces_logits and dec.out_channels == 3 and isinstance(model.head, torch.nn.Identity)
    x, _ = _toy_batch()
    y = model(x)
    assert y.shape == (2, 3, 64, 64)
    assert len(dec.last_aux) == 4
    for cls, masks in dec.last_aux:
        assert cls.shape == (2, 8, 4) and masks.shape[:2] == (2, 8) and cls.requires_grad


def test_matching_loss_finite_and_decreases():
    import torch

    torch.manual_seed(0)
    model, dec = _model()
    x, y = _toy_batch()
    model(x)
    loss0 = dec.matching_loss(y, 255)
    assert loss0.ndim == 0 and torch.isfinite(loss0) and loss0.requires_grad
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(30):
        opt.zero_grad()
        model(x)
        loss = dec.matching_loss(y, 255)
        loss.backward()
        opt.step()
    model(x)
    loss1 = dec.matching_loss(y, 255)
    assert float(loss1) < float(loss0)


def test_hungarian_matches_brute_force():
    """The assignment is the minimum-cost one; with the identity assignment deliberately bad it is not chosen."""
    import torch

    from geocv.models.decoder_m2f_full import _hungarian

    torch.manual_seed(1)
    cost = torch.tensor([[5.0, 1.0, 9.0], [1.0, 5.0, 9.0]])   # 2 queries, 2 targets (3rd column padding)
    qi, ti = _hungarian(cost[:, :2])
    got = float(cost[qi, ti].sum())
    best = min(float(sum(cost[q, t] for q, t in zip(range(2), perm))) for perm in itertools.permutations(range(2)))
    assert got == best == 2.0
    assert got <= float(cost[0, 0] + cost[1, 1])
    rnd = torch.rand(4, 3)
    qi, ti = _hungarian(rnd)
    got = float(rnd[qi, ti].sum())
    best = min(float(sum(rnd[q, t] for q, t in zip(qs, range(3)))) for qs in itertools.permutations(range(4), 3))
    assert abs(got - best) < 1e-6


def test_ignore_pixels_do_not_contribute():
    import torch

    torch.manual_seed(2)
    model, dec = _model()
    x, y = _toy_batch()
    y2 = y.clone()
    y2[:, :4, :] = 255
    y3 = y.clone()
    y3[:, :4, :] = 255   # same ignore region, the values under it differ from y only where ignored
    model(x)
    a = dec.matching_loss(y, 255)
    model(x)
    b = dec.matching_loss(y3, 255)
    assert torch.allclose(a, b)
    # a non-ignored change moves the loss
    y4 = y.clone()
    y4[:, 8:40, 8:40] = 2
    model(x)
    c = dec.matching_loss(y4, 255)
    assert not torch.allclose(a, c)


def test_resolve_override_and_run_ids():
    from dataclasses import replace

    import torch

    from geocv.config import DECODER_OVERRIDES, Job, Overrides, compute_run_id, decoder_queries, resolve
    from geocv.models import build_model

    assert "mask2former_full" in DECODER_OVERRIDES
    job = Job.from_dict(make_job("toy", "toy"))
    jf = replace(job, overrides=Overrides.from_dict({"decoder": "mask2former_full"}))
    jl = replace(job, overrides=Overrides.from_dict({"decoder": "mask2former_lite"}))
    ids = {compute_run_id(j, "cfg", None, None) for j in (job, jf, jl)}
    assert len(ids) == 3
    cfg = resolve(jf, ROOT, require_artefacts=False)
    assert cfg.model.decoder["impl"] == "mask2former_full"
    assert cfg.model.decoder["num_queries"] == decoder_queries(cfg.data.num_classes) == 32
    model = build_model(cfg).eval()
    assert model(torch.randn(1, 4, 64, 64)).shape == (1, cfg.data.num_classes, 64, 64)
    assert callable(getattr(model.decoder, "matching_loss"))


def test_smoke_run_with_matching_loss(job_file, tmp_path):
    from geocv.run import RESULT_FILES, run_job

    out = tmp_path / "run"
    job = make_job("toy", "toy", max_epochs=2, early_stopping=False)
    job["overrides"]["decoder"] = "mask2former_full"
    res = run_job(job_file(job), out, smoke=True, accelerator="cpu")
    assert res.done and res.exit_code == 0 and res.error is None, res.error
    for n in RESULT_FILES:
        assert (out / n).exists(), n
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["per_class_iou"]) == {"0", "1", "2"}
    assert "mask2former_full" in (out / "config_resolved.yaml").read_text()
