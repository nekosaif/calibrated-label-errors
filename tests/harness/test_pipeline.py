"""End-to-end CPU smoke of run.py on the toy model/dataset, model construction and training-module behaviour."""

from __future__ import annotations

import csv
import io
import json
import os

import pytest

from harness_helpers import ROOT, make_job, requires_torch

pytestmark = requires_torch


def _files_in_order(out_dir):
    names = ["config_resolved.yaml", "curves.csv", "metrics.json", "per_class.csv", "manifest.json", "log.txt", "DONE"]
    for n in names:
        assert (out_dir / n).exists(), n
    return names


def test_smoke_run_writes_results_in_protocol_order(job_file, tmp_path):
    from geocv.run import MANIFEST_KEYS, METRICS_KEYS, RESULT_FILES, run_job
    from geocv.train import CURVES_COLUMNS, parse_progress

    out = tmp_path / "run"
    stream = io.StringIO()
    res = run_job(job_file(make_job("toy", "toy", keep_checkpoint=True)), out, smoke=True, accelerator="cpu",
                  progress_stream=stream)
    assert res.done and res.exit_code == 0 and res.error is None
    assert _files_in_order(out) == list(RESULT_FILES)
    # write order as recorded by the harness: the seven protocol files in order, DONE last
    protocol = [f for f in res.files_written if f in RESULT_FILES]
    assert protocol == list(RESULT_FILES)
    assert res.files_written[-1] == "DONE" and (out / "DONE").read_text() == ""
    # mtimes are non-decreasing along the protocol order
    times = [os.stat(out / f).st_mtime_ns for f in RESULT_FILES]
    assert times == sorted(times)
    # metrics / manifest keys
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(METRICS_KEYS) <= set(metrics)
    assert set(metrics["per_class_iou"]) == {"0", "1", "2"} and metrics["n_params"] > 0
    assert metrics["best_epoch"] >= 1 and metrics["stop_epoch"] >= metrics["best_epoch"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert tuple(manifest) == MANIFEST_KEYS and manifest["precision"] == "32-true" and manifest["compile"] is False
    # curves
    rows = list(csv.DictReader((out / "curves.csv").open()))
    assert tuple(rows[0]) == CURVES_COLUMNS and len(rows) >= 1
    assert json.loads(rows[0]["memorisation_rate_per_class"]) == {} and rows[0]["memorisation_rate"] == "nan"
    # per_class.csv
    pc = list(csv.DictReader((out / "per_class.csv").open()))
    assert [r["class_name"] for r in pc] == ["bg", "blob", "ring"]
    # PROGRESS lines parse and carry the agent's keys
    lines = [parse_progress(l) for l in stream.getvalue().splitlines()]
    lines = [p for p in lines if p is not None]
    assert lines and set(lines[0]) == {"epoch", "step", "val_miou_noisy", "val_miou_clean", "train_loss", "eta_min"}
    # kept run: bf16 checkpoint + qualitative tiles
    cks = list((out / "checkpoints").glob("*.pt"))
    assert len(cks) == 1 and len(list((out / "qualitative").iterdir())) == 4
    import torch

    state = torch.load(cks[0], map_location="cpu")["state_dict"]
    assert all(v.dtype == torch.bfloat16 for v in state.values() if v.is_floating_point())
    # resolved config dumps precision/torch/env
    text = (out / "config_resolved.yaml").read_text()
    assert "env:" in text and "run_id:" in text and "mask_sha:" in text
    # a finished dir is not overwritten without --force
    res2 = run_job(job_file(make_job("toy", "toy")), out, smoke=True, accelerator="cpu")
    assert not res2.done and "DONE" in (res2.error or "")


def test_noisy_run_memorisation_and_no_checkpoint(toy_masks, job_file, tmp_path):
    from geocv.run import run_job

    out = tmp_path / "noisy"
    stream = io.StringIO()
    job = make_job("toy", "toy", condition="shift", level="L2", max_epochs=4, early_stopping=False, class_weighted=True)
    res = run_job(job_file(job), out, smoke=False, accelerator="cpu", progress_stream=stream)
    assert res.done, res.error
    rows = list(csv.DictReader((out / "curves.csv").open()))
    assert len(rows) == 2 and [int(r["epoch"]) for r in rows] == [2, 4]
    for r in rows:
        rate = float(r["memorisation_rate"])
        assert 0.0 <= rate <= 1.0
        per = json.loads(r["memorisation_rate_per_class"])
        assert per and all(0.0 <= v <= 1.0 for v in per.values())
        assert r["val_miou_noisy"] != "nan" and r["val_miou_clean"] != "nan"
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["stop_epoch"] == 4 and 0.0 <= metrics["test_miou"] <= 1.0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["mask_sha"] is not None and len(manifest["mask_sha"]) == 64
    assert not (out / "checkpoints").exists() and not (out / "qualitative").exists()
    assert "PROGRESS" in stream.getvalue()


def test_failure_leaves_log_and_no_done(job_file, tmp_path):
    from geocv.run import run_job

    bad = make_job("toy", "toy")
    bad["model"] = "no_such_model"
    res = run_job(job_file(bad), tmp_path / "bad", smoke=True, accelerator="cpu")
    assert not res.done and res.exit_code == 1 and "ConfigError" in (res.error or "")
    assert (tmp_path / "bad" / "log.txt").exists() and not (tmp_path / "bad" / "DONE").exists()


def test_cli_exit_codes(job_file, tmp_path, capsys):
    from geocv.run import main

    code = main(["--job", str(job_file(make_job("toy", "toy"))), "--out", str(tmp_path / "cli"), "--smoke", "--accelerator", "cpu"])
    assert code == 0 and (tmp_path / "cli" / "DONE").exists()
    assert "PROGRESS {" in capsys.readouterr().out


# ----------------------------------------------------------------------------- model behaviour


def test_frozen_encoder_requires_grad_and_bn_eval():
    import torch

    from geocv.config import Job, resolve
    from geocv.models import build_model

    cfg = resolve(Job.from_dict(make_job("toy", "toy", frozen_encoder=True)), ROOT, require_artefacts=False)
    assert cfg.train.lr == pytest.approx(2e-3)  # frozen hparams row
    model = build_model(cfg)
    assert all(not p.requires_grad for p in model.encoder.raw.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters()) and model.n_trainable < model.n_params
    model.train()
    bns = [m for m in model.encoder.raw.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bns and all(not m.training for m in bns) and model.decoder.training
    y = model(torch.randn(2, 4, 32, 32))
    assert y.shape == (2, 3, 32, 32)
    y.sum().backward()
    assert all(p.grad is None for p in model.encoder.raw.parameters())
    assert any(p.grad is not None for p in model.decoder.parameters())


def test_unfrozen_model_trains_all_params_and_handles_odd_sizes():
    import torch

    from geocv.config import Job, resolve
    from geocv.models import build_model
    from geocv.models.tiled import tiled_logits

    cfg = resolve(Job.from_dict(make_job("toy", "toy")), ROOT, require_artefacts=False)
    model = build_model(cfg)
    assert model.n_trainable == model.n_params
    model.eval()
    out = tiled_logits(model, torch.randn(1, 4, 64, 64), 32, 3)
    assert out.shape == (1, 3, 64, 64)


def test_terratorch_unet_decoder_with_toy_encoder():
    pytest.importorskip("terratorch")
    import torch

    from geocv.models.decoder import build_decoder
    from geocv.models.encoders import ToyConvEncoder
    from geocv.models.segmodel import SegModel
    from geocv.config import EncoderSpec
    from geocv.models.encoders import EncoderPyramid

    spec = EncoderSpec(registry="toy", id="toy_conv", kwargs={}, feature_format="nchw", embed_dims=[8, 16, 32, 64],
                       pyramid="none", band_kwarg={"style": "in_chans"})
    enc = EncoderPyramid(ToyConvEncoder(3, 8), spec)
    dec = build_decoder("terratorch_unet", enc.channels, [32, 16, 8, 8])
    model = SegModel(enc, dec, 5)
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 5, 64, 64)


def test_tokens_to_nchw_and_learned_pyramid():
    pytest.importorskip("terratorch")
    import torch

    from geocv.config import EncoderSpec
    from geocv.models.encoders import EncoderPyramid, tokens_to_nchw

    x = torch.randn(2, 1 + 16, 6)
    assert tokens_to_nchw(x, drop_leading=1).shape == (2, 6, 4, 4)
    with pytest.raises(ValueError):
        tokens_to_nchw(x)  # 17 tokens are not a square grid

    class FakeViT(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return [torch.randn(b, 1 + 196, 32) for _ in range(6)]

    spec = EncoderSpec(registry="toy", id="fake", kwargs={}, feature_format="tokens_cls", embed_dims=[32] * 4,
                       pyramid="learned", band_kwarg={"style": "none"}, select_indices=[1, 2, 4, 5])
    enc = EncoderPyramid(FakeViT(), spec)
    feats = enc(torch.randn(2, 3, 224, 224))
    assert [tuple(f.shape[-2:]) for f in feats] == [(56, 56), (28, 28), (14, 14), (7, 7)]
    assert enc.channels == [8, 16, 32, 32]


def test_segformer_mlp_decoder_with_toy_encoder():
    """N7 second decoder: SegFormer all-MLP head over the 4-level toy pyramid, output at the input size."""
    import torch

    from geocv.config import EncoderSpec
    from geocv.models.decoder import build_decoder
    from geocv.models.encoders import EncoderPyramid, ToyConvEncoder
    from geocv.models.segmodel import SegModel

    spec = EncoderSpec(registry="toy", id="toy_conv", kwargs={}, feature_format="nchw", embed_dims=[8, 16, 32, 64],
                       pyramid="none", band_kwarg={"style": "in_chans"})
    enc = EncoderPyramid(ToyConvEncoder(3, 8), spec)
    dec = build_decoder("segformer_mlp", enc.channels, [32])
    assert dec.out_channels == 32
    model = SegModel(enc, dec, 5)
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 5, 64, 64)
    assert model(torch.randn(1, 3, 72, 56)).shape == (1, 5, 72, 56)


def test_decoder_override_changes_run_id_only_when_set():
    """A null decoder override leaves every pre-N7 run_id unchanged; segformer_mlp gives a different id."""
    from dataclasses import replace

    from geocv.config import Job, Overrides, compute_run_id

    job = Job.from_dict({"job_id": "j", "run_id": None, "block": "A1", "model": "toy", "dataset": "toy",
                         "condition": "clean", "level": "clean", "seed": 1, "noise_seed": 1, "overrides": {}})
    base = compute_run_id(job, "cfg", None, None)
    legacy = replace(job, overrides=Overrides.from_dict({"keep_checkpoint": True}))
    assert compute_run_id(legacy, "cfg", None, None) == base
    seg = replace(job, overrides=Overrides.from_dict({"decoder": "segformer_mlp"}))
    assert compute_run_id(seg, "cfg", None, None) != base
    with pytest.raises(Exception):
        Overrides.from_dict({"decoder": "upernet"})


# ----------------------------------------------------------------------------- N9 / N10 query-based decoders

def _toy_pyramid():
    from geocv.config import EncoderSpec
    from geocv.models.encoders import EncoderPyramid, ToyConvEncoder

    spec = EncoderSpec(registry="toy", id="toy_conv", kwargs={}, feature_format="nchw", embed_dims=[8, 16, 32, 64],
                       pyramid="none", band_kwarg={"style": "in_chans"})
    return EncoderPyramid(ToyConvEncoder(3, 8), spec)


@pytest.mark.parametrize("impl,kw", [("mask2former_lite", {"num_queries": 16, "dec_layers": 3, "heads": 8}),
                                     ("mask2former_full", {"num_queries": 16, "dec_layers": 3, "heads": 8}),
                                     ("sam_lite", {"depth": 2, "heads": 8})])
def test_query_decoders_shapes_and_backward(impl, kw):
    """N9 Mask2Former-lite / N10 SAM-lite: class logits at the input size for 64x64 and odd sizes, through SegModel
    (identity head), with a gradient on every decoder parameter after one cross-entropy step."""
    import torch

    from geocv.models.decoder import build_decoder
    from geocv.models.segmodel import SegModel

    enc = _toy_pyramid()
    dec = build_decoder(impl, enc.channels, [64], num_classes=5, **kw)
    assert dec.produces_logits and dec.out_channels == 5
    model = SegModel(enc, dec, 5)
    assert isinstance(model.head, torch.nn.Identity)
    for hw in ((64, 64), (72, 56), (50, 46)):
        assert model(torch.randn(2, 3, *hw)).shape == (2, 5, *hw)
    y = model(torch.randn(2, 3, 64, 64))
    loss = torch.nn.functional.cross_entropy(y, torch.randint(0, 5, (2, 64, 64)))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in dec.parameters())
    with pytest.raises(ValueError):
        SegModel(enc, build_decoder(impl, enc.channels, [64], num_classes=4, **kw), 5)   # class count must match
    with pytest.raises(ValueError):
        build_decoder(impl, enc.channels, [64])                                          # needs num_classes
    with pytest.raises(ValueError):
        build_decoder("segformer_mlp", enc.channels, [64], num_queries=8)                # no extra keys for the MLP head


def test_decoder_param_counts_printed():
    """Decoder parameter counts over the ViT-L (4 x 1024) and ResNet-50 pyramids at 2 and 13 classes, printed for the
    report (pytest -s); the query-based heads stay within an order of magnitude of the SegFormer head and far below the
    UNet decoder (about 15 M)."""
    from geocv.models.decoder import build_decoder
    from geocv.models.encoders import count_params

    for name, ch in (("ViT-L", [1024] * 4), ("ResNet-50", [256, 512, 1024, 2048])):
        segf = count_params(build_decoder("segformer_mlp", ch, [256]))
        for nc, nq in ((2, 16), (13, 32)):
            m2f = count_params(build_decoder("mask2former_lite", ch, [256], num_classes=nc, num_queries=nq, dec_layers=3, heads=8))
            sam = count_params(build_decoder("sam_lite", ch, [256], num_classes=nc, depth=2, heads=8))
            print(f"{name} C={nc}: segformer_mlp {segf / 1e6:.2f} M, mask2former_lite {m2f / 1e6:.2f} M, sam_lite {sam / 1e6:.2f} M")
            assert segf < m2f < 10 * segf and segf < sam < 10 * segf


def test_resolve_query_decoders_and_run_id_distinct_across_decoders():
    """config.resolve builds each override's decoder config (Mask2Former-lite queries by class count) and the four
    decoders (UNet, SegFormer, Mask2Former-lite, SAM-lite) give four distinct run ids; the null override keeps the id."""
    from dataclasses import replace

    import torch

    from geocv.config import DECODER_OVERRIDES, Job, Overrides, compute_run_id, decoder_queries, resolve
    from geocv.models import build_model

    assert DECODER_OVERRIDES == ("segformer_mlp", "mask2former_lite", "sam_lite", "mask2former_full",
                                 "sam_pretrained")   # N11 added later, N15
    assert decoder_queries(2) == 16 and decoder_queries(13) == 32
    job = Job.from_dict(make_job("toy", "toy"))
    ids = {compute_run_id(job, "cfg", None, None)}
    for dec in DECODER_OVERRIDES:
        j = replace(job, overrides=Overrides.from_dict({"decoder": dec}))
        ids.add(compute_run_id(j, "cfg", None, None))
        cfg = resolve(j, ROOT, require_artefacts=False)
        assert cfg.model.decoder["impl"] == dec and cfg.model.decoder["channels"] == [256]
        if dec in ("mask2former_lite", "mask2former_full"):
            assert cfg.model.decoder["num_queries"] == decoder_queries(cfg.data.num_classes)
        if dec == "sam_pretrained":   # N15: needs the pinned SAM ViT-B weights in the local HF cache
            from geocv.models.sam_weights import SAMWeightsNotCachedError, sam_checkpoint_path
            try:
                sam_checkpoint_path(local_files_only=True)
            except SAMWeightsNotCachedError:
                continue
        model = build_model(cfg).eval()
        assert model(torch.randn(2, 4, 64, 64)).shape == (2, cfg.data.num_classes, 64, 64)
    assert len(ids) == len(DECODER_OVERRIDES) + 1   # UNet + every override
