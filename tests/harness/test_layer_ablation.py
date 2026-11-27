"""N20 layer ablation: partial freezing (overrides.freeze_blocks) and the per-layer diagnostics
(overrides.layer_diag, geocv.layer_diag), and the rule that neither changes any job that does not set them."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from harness_helpers import ROOT, make_job, requires_torch

TOY_VIT = """\
name: toy_vit
encoder:
  registry: timm
  id: vit_tiny_patch16_224
  kwargs: {features_only: true, out_indices: [0, 1, 2, 3], in_chans: 3, img_size: 32, depth: 4, dynamic_img_size: true}
  feature_format: nchw
  embed_dims: [192, 192, 192, 192]
  pyramid: learned
  band_kwarg: {style: none}
  fixed_rgb: true
normalisation: {scheme: dataset_zscore}
decoder: {impl: simple_unet, channels: [32, 16, 8, 8]}
hparams:
  full: {toy: {lr: 1.0e-3, batch: 4}}
  frozen: {toy: {lr: 2.0e-3, batch: 4}}
weight_decay: 0.01
lr_schedule: {type: constant}
allow_random_init: false
"""
PRE_N20_OVERRIDE_KEYS = {"frozen_encoder", "train_subset", "val_labels", "lr_mult", "bands", "max_epochs", "class_weighted",
                         "init", "early_stopping", "keep_checkpoint", "decoder", "loss"}


@pytest.fixture
def vit_repo(tmp_path, monkeypatch):
    """A repo root with the toy dataset and a 4-block ViT-Tiny model YAML (random weights, nothing downloaded)."""
    pytest.importorskip("timm")
    import timm

    root = tmp_path / "repo"
    (root / "configs" / "models").mkdir(parents=True)
    (root / "configs" / "datasets" / "subsets").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "grid.yaml", root / "configs" / "grid.yaml")
    shutil.copy(ROOT / "configs" / "datasets" / "toy.yaml", root / "configs" / "datasets" / "toy.yaml")
    for f in (ROOT / "configs" / "datasets" / "subsets").glob("toy_*"):
        shutil.copy(f, root / "configs" / "datasets" / "subsets" / f.name)
    (root / "configs" / "models" / "toy_vit.yaml").write_text(TOY_VIT)
    orig = timm.create_model
    monkeypatch.setattr(timm, "create_model", lambda name, pretrained=False, **kw: orig(name, pretrained=False, **kw))
    monkeypatch.setenv("GEOCV_DATA", str(tmp_path / "data"))
    return root


def _resolve(root, **ov):
    from geocv.config import Job, resolve

    return resolve(Job.from_dict(make_job("toy_vit", "toy", **ov)), root, require_artefacts=False)


# --------------------------------------------------------------------------- the default is unchanged

def test_overrides_default_off_and_validated():
    from geocv.config import ConfigError, Overrides

    ov = Overrides.from_dict({})
    assert ov.freeze_blocks is None and ov.layer_diag is False
    assert Overrides.from_dict({"freeze_blocks": 18, "layer_diag": True}).freeze_blocks == 18
    for bad in ({"freeze_blocks": -1}, {"freeze_blocks": True}, {"freeze_blocks": 1.5}, {"layer_diag": "yes"},
                {"freeze_blocks": 2, "frozen_encoder": True}, {"freeze_blocks": 2, "init": "random"},
                {"freeze_block": 2}, {"trainable_blocks": 6}):
        with pytest.raises(ConfigError):
            Overrides.from_dict(bad)


def test_run_id_and_resolved_config_move_only_when_an_override_is_set():
    """A job without the two overrides has the run id and the resolved-config keys it had before them; setting either
    gives a new run id (its own result directory), as the decoder and loss overrides do."""
    from geocv.config import Job, compute_run_id, resolve

    base = make_job("toy", "toy")
    job = Job.from_dict(base)
    rc = resolve(job, ROOT, require_artefacts=False)
    assert set(rc.to_dict()["overrides"]) == PRE_N20_OVERRIDE_KEYS
    assert "freeze_blocks" not in rc.to_yaml() and "layer_diag" not in rc.to_yaml()
    # the canonical run-id input of a default job has no trace of the new keys: same id as with the keys spelled out unset
    spelled = Job.from_dict(dict(base, overrides=dict(base["overrides"], freeze_blocks=None, layer_diag=False)))
    assert compute_run_id(job, "h", None, None) == compute_run_id(spelled, "h", None, None)
    ids = {compute_run_id(Job.from_dict(dict(base, overrides=dict(base["overrides"], **extra))), "h", None, None)
           for extra in ({}, {"layer_diag": True}, {"freeze_blocks": 0}, {"freeze_blocks": 2},
                         {"freeze_blocks": 2, "layer_diag": True})}
    assert len(ids) == 5
    diag = resolve(Job.from_dict(dict(base, overrides=dict(base["overrides"], layer_diag=True))), ROOT, require_artefacts=False)
    assert diag.to_dict()["overrides"]["layer_diag"] is True and "freeze_blocks" not in diag.to_dict()["overrides"]


def test_every_queued_job_keeps_its_run_id():
    """Run-id stability of every job file: the harness's run id of each job equals the one in the file, for every block
    whose (model, dataset) config hash is still the one it was bound with (all of them today)."""
    from geocv.config import Job, compute_run_id, config_hash

    hashes: dict[tuple[str, str], str] = {}
    n = moved = 0
    for p in sorted((ROOT / "fleet" / "queues").glob("grid*.jsonl")):
        if p.name.endswith(".remap.jsonl") or p.name == "grid_n20.jsonl":
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            if j["condition"] in ("WORST", "WORST2") or not j.get("run_id") or j["block"] == "N17":
                continue      # N17: hardware replicates, their run ids are salted by design
            key = (j["model"], j["dataset"])
            if key not in hashes:
                hashes[key] = config_hash(ROOT, *key)
            job = Job.from_dict({k: j[k] for k in ("job_id", "model", "dataset", "condition", "level", "seed", "noise_seed",
                                                   "overrides", "block", "lane", "run_id", "mask_sha", "subset_sha")})
            n += 1
            moved += compute_run_id(job, hashes[key], j["mask_sha"], j["subset_sha"]) != j["run_id"]
    assert n > 10000 and moved == 0, f"{moved} of {n} run ids moved"


# --------------------------------------------------------------------------- partial freezing

@requires_torch
def test_freeze_blocks_trainable_parameter_counts_per_depth(vit_repo):
    import torch

    from geocv.layer_diag import check_freeze
    from geocv.models import build_model
    from geocv.models.encoders import find_vit

    full = build_model(_resolve(vit_repo))
    vit = find_vit(full.encoder.raw)
    depth = len(vit.blocks)
    per_block = [sum(p.numel() for p in b.parameters()) for b in vit.blocks]
    norm = sum(p.numel() for p in vit.norm.parameters())
    n_enc = sum(p.numel() for p in full.encoder.raw.parameters())
    assert depth == 4 and full.freeze_blocks is None and full.n_trainable == full.n_params
    assert check_freeze(full, None, False)["n_trainable_encoder_params"] == n_enc
    outside = full.n_params - n_enc                      # neck + decoder + head: always trained
    for k in range(depth + 1):
        cfg = _resolve(vit_repo, freeze_blocks=k)
        assert cfg.train.lr == pytest.approx(1.0e-3) and not cfg.model.frozen_encoder      # the full-fine-tune recipe
        m = build_model(cfg)
        info = check_freeze(m, k, False)
        assert info["n_trainable_encoder_params"] == sum(per_block[k:]) + norm
        assert info["n_trainable_encoder_blocks"] == depth - k and info["encoder_depth"] == depth
        assert m.n_trainable == outside + sum(per_block[k:]) + norm
        v = find_vit(m.encoder.raw)
        assert not any(p.requires_grad for p in v.patch_embed.parameters())
        assert not v.cls_token.requires_grad and not v.pos_embed.requires_grad
        assert all(not p.requires_grad for b in v.blocks[:k] for p in b.parameters())
        assert all(p.requires_grad for b in v.blocks[k:] for p in b.parameters())
        m.train()
        assert not v.patch_embed.training and all(not b.training for b in v.blocks[:k])
        assert all(b.training for b in v.blocks[k:]) and m.decoder.training
        # one optimiser step moves the trainable blocks and the decoder, never the frozen part
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
        m(torch.randn(2, 3, 32, 32)).mean().backward()
        opt.step()
        changed = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
        assert not any(n.startswith(("encoder.raw.model.patch_embed", "encoder.raw.model.cls_token")) for n in changed)
        assert not any(n.startswith(tuple(f"encoder.raw.model.blocks.{i}." for i in range(k))) for n in changed)
        if k < depth:
            assert any(n.startswith(f"encoder.raw.model.blocks.{depth - 1}.") for n in changed)
        assert any(n.startswith("decoder.") for n in changed)
    with pytest.raises(ValueError):
        build_model(_resolve(vit_repo, freeze_blocks=depth + 1))
    frozen = build_model(_resolve(vit_repo, frozen_encoder=True))
    assert check_freeze(frozen, None, True)["n_trainable_encoder_params"] == 0


@requires_torch
def test_check_freeze_catches_a_model_that_is_not_what_the_job_asks(vit_repo):
    from geocv.layer_diag import check_freeze
    from geocv.models import build_model

    full = build_model(_resolve(vit_repo))
    with pytest.raises(RuntimeError, match="freeze_blocks=2"):      # what an old worker would have built: all trainable
        check_freeze(full, 2, False)
    part = build_model(_resolve(vit_repo, freeze_blocks=2))
    with pytest.raises(RuntimeError):
        check_freeze(part, 3, False)
    with pytest.raises(RuntimeError, match="fully trainable"):
        check_freeze(part, None, False)
    next(part.encoder.raw.model.blocks[0].parameters()).requires_grad_(True)
    with pytest.raises(RuntimeError, match="not realised"):
        check_freeze(part, 2, False)


@requires_torch
def test_freeze_blocks_needs_a_vit():
    from geocv.config import Job, resolve
    from geocv.models import build_model

    cfg = resolve(Job.from_dict(make_job("toy", "toy", freeze_blocks=1)), ROOT, require_artefacts=False)
    with pytest.raises(ValueError, match="ViT"):
        build_model(cfg)


# --------------------------------------------------------------------------- diagnostics

def test_linear_cka_properties():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from geocv.layer_diag import linear_cka

    rng = np.random.default_rng(0)
    for n, d in ((200, 16), (40, 64)):                 # feature form and Gram form
        x = rng.normal(size=(n, d))
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        assert linear_cka(x, x) == pytest.approx(1.0)
        assert linear_cka(x, 3.0 * x @ q + 5.0) == pytest.approx(1.0)        # rotation, isotropic scale, shift
        y = rng.normal(size=(n, d))
        assert linear_cka(x, y) == pytest.approx(linear_cka(y, x))
        assert linear_cka(x, y) < 0.9
    x, y = rng.normal(size=(500, 4)), rng.normal(size=(500, 4))
    assert linear_cka(x, y) < 0.05                                           # independent features, many samples
    a, b = rng.normal(size=(30, 50)), rng.normal(size=(30, 50))
    xc, yc = a - a.mean(0), b - b.mean(0)                                    # the two forms agree
    feat = np.linalg.norm(yc.T @ xc) ** 2 / (np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc))
    assert linear_cka(a, b) == pytest.approx(feat)
    assert np.isnan(linear_cka(np.ones((10, 3)), x[:10, :3]))
    with pytest.raises(ValueError):
        linear_cka(x, y[:10])


def test_boundary_band_matches_the_boundary_iou_construction():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from scipy import ndimage

    from geocv.layer_diag import RegionConfusion, label_boundary_band

    t = np.zeros((1, 12, 12), np.int64)
    t[0, :, 6:] = 1                                     # one vertical class boundary between columns 5 and 6
    band = label_boundary_band(t, 255, 2)
    assert band[0].sum() == 12 * 4 and band[0, :, 4:8].all() and not band[0, :, :4].any()   # the tile edge is no boundary
    rng = np.random.default_rng(1)
    lab = rng.integers(0, 3, size=(3, 8, 8)).repeat(5, axis=1).repeat(5, axis=2)             # 40 x 40 blocky labels
    lab[0, :6, :] = 255
    lab[2, 10:20, 10:25] = 255
    for d in (1, 2, 3):
        got = label_boundary_band(lab, 255, d)
        ign = lab == 255
        want = np.zeros_like(got)
        for c in range(3):                              # geocv.metrics._boundary_band, the tile edge not a contour
            mask = lab == c
            eroded = ndimage.binary_erosion(mask | ign, structure=np.ones((1, 3, 3), bool), iterations=d, border_value=1)
            want |= mask & ~eroded
        assert np.array_equal(got, want) and not got[ign].any()
    from geocv import metrics as M

    pred = rng.integers(0, 3, size=lab.shape)
    reg = RegionConfusion(3, 255, 2)
    reg.update(pred[:2], lab[:2])
    reg.update(pred[2:], lab[2:])
    total = np.asarray(M.confusion_matrix(pred, lab, 3, 255))
    assert np.array_equal(reg.band + reg.interior, total)
    out = reg.result()
    assert out["band"]["n_pixels"] + out["interior"]["n_pixels"] == int((lab != 255).sum())
    assert out["d_px"] == 2 and 0 < out["band_fraction"] < 1
    assert out["band"]["error_rate"] == pytest.approx(1 - np.trace(reg.band) / reg.band.sum())
    assert len(out["band"]["per_class_iou"]) == 3 and len(out["interior"]["confusion_matrix"]) == 3


@requires_torch
def test_weight_drift_and_cka_on_a_tiny_vit(vit_repo):
    import torch

    from geocv.layer_diag import cka_vs_pretrained, param_groups, snapshot, weight_drift
    from geocv.models import build_model

    torch.manual_seed(0)
    m = build_model(_resolve(vit_repo))
    raw = m.encoder.raw
    theta0 = snapshot(raw)
    groups = [g for g, _ in param_groups(raw)]
    assert groups == ["patch_embed", "tokens", "block_00", "block_01", "block_02", "block_03"]
    d0 = weight_drift(raw, theta0)
    assert d0["rel"] == [0.0] * 6 and d0["encoder_rel"] == 0.0 and sum(d0["n_params"]) == sum(p.numel() for p in raw.parameters())
    tiles = [torch.randn(3, 64, 64) for _ in range(6)]
    same = cka_vs_pretrained(m, theta0, tiles, 32, 3, torch.device("cpu"))
    assert same["layers"] == ["patch_embed", "block_00", "block_01", "block_02", "block_03"]
    assert same["n_samples"] == 54 and same["dim"] == 192 and same["linear_cka"] == pytest.approx([1.0] * 5)
    # block 2 scaled by 1.5: its relative drift is 0.5, the others are 0; the features change from block 2 on only
    with torch.no_grad():
        for p in raw.model.blocks[2].parameters():
            p.mul_(1.5)
    tuned = {k: v.clone() for k, v in raw.state_dict().items()}
    d = weight_drift(raw, theta0)
    assert d["rel"][4] == pytest.approx(0.5, rel=1e-5) and [d["rel"][i] for i in (0, 1, 2, 3, 5)] == [0.0] * 5
    assert 0 < d["encoder_rel"] < 0.5 and d["abs"][4] == pytest.approx(0.5 * d["norm0"][4], rel=1e-5)
    cka = cka_vs_pretrained(m, theta0, tiles, 32, 3, torch.device("cpu"))
    assert cka["linear_cka"][:3] == pytest.approx([1.0] * 3) and cka["linear_cka"][3] < 0.999
    assert all(torch.equal(v, tuned[k]) for k, v in raw.state_dict().items())       # the tuned weights are put back


# --------------------------------------------------------------------------- the real harness, end to end on CPU

def _run(vit_repo, job_file, tmp_path, name, **ov):
    from geocv.run import run_job

    out = tmp_path / name
    res = run_job(job_file(make_job("toy_vit", "toy", max_epochs=2, early_stopping=False, **ov), f"{name}.json"), out,
                  smoke=False, repo_root=vit_repo, accelerator="cpu")
    assert res.done and res.error is None, res.error
    return json.loads((out / "metrics.json").read_text()), json.loads((out / "manifest.json").read_text()), out


@requires_torch
def test_harness_run_with_partial_freezing_and_diagnostics(vit_repo, job_file, tmp_path):
    np = pytest.importorskip("numpy")
    from geocv.layer_diag import MANIFEST_KEYS as LAYER_KEYS
    from geocv.run import MANIFEST_KEYS, METRICS_KEYS

    met, man, out = _run(vit_repo, job_file, tmp_path, "part", freeze_blocks=2, layer_diag=True)
    assert set(METRICS_KEYS) <= set(met) and tuple(man) == MANIFEST_KEYS + LAYER_KEYS
    assert man["freeze_blocks"] == 2 and man["encoder_depth"] == 4 and man["n_trainable_encoder_blocks"] == 2
    assert 0 < man["n_trainable_encoder_params"] < man["n_encoder_params"] and man["layer_diag"] is True
    assert man["frozen_encoder"] is False
    d = met["layer_diag"]
    assert d["version"] == 1 and d["encoder"]["freeze_blocks"] == 2
    assert d["encoder"]["n_trainable_encoder_params"] == man["n_trainable_encoder_params"]
    dr = d["drift"]
    assert dr["groups"] == ["patch_embed", "tokens", "block_00", "block_01", "block_02", "block_03"]
    assert dr["trainable"] == [False, False, False, False, True, True]     # timm prunes the final norm of a feature net
    assert dr["rel"][:4] == [0.0] * 4 and dr["rel"][4] > 0 and dr["rel"][5] > 0 and dr["encoder_rel"] > 0
    ck = d["cka"]
    assert ck["layers"] == ["patch_embed", "block_00", "block_01", "block_02", "block_03"]
    assert ck["linear_cka"][:3] == pytest.approx([1.0] * 3) and 0 < ck["linear_cka"][4] <= 1.0 + 1e-9
    assert ck["n_tiles"] == 6 and ck["crops_per_tile"] == 9 and ck["n_samples"] == 54 and ck["tile_seed"] == 0
    reg = d["region"]
    assert reg["d_px"] == met["boundary_d_px"] == 2
    total = np.array(reg["band"]["confusion_matrix"]) + np.array(reg["interior"]["confusion_matrix"])
    from geocv import metrics as M

    assert M.miou(total) == pytest.approx(met["test_miou"])                       # the regions add up to the test matrix
    assert 0 < reg["band_fraction"] < 1 and set(d["wall_s"]) == {"drift", "cka", "region", "total"}
    log = (out / "log.txt").read_text()
    assert "layer ablation: freeze_blocks 2, encoder depth 4, trainable encoder blocks 2" in log and "layer_diag: drift" in log
    text = (out / "config_resolved.yaml").read_text()
    assert "freeze_blocks: 2" in text and "layer_diag: true" in text


@requires_torch
def test_harness_reference_runs_all_trainable_and_frozen(vit_repo, job_file, tmp_path):
    met, man, _ = _run(vit_repo, job_file, tmp_path, "full", layer_diag=True)
    d = met["layer_diag"]
    assert man["freeze_blocks"] is None and man["n_trainable_encoder_params"] == man["n_encoder_params"]
    assert all(d["drift"]["trainable"]) and all(r > 0 for r in d["drift"]["rel"])
    assert all(0 < c <= 1.0 + 1e-9 for c in d["cka"]["linear_cka"])
    met, man, _ = _run(vit_repo, job_file, tmp_path, "frozen", frozen_encoder=True, layer_diag=True)
    d = met["layer_diag"]
    assert man["frozen_encoder"] is True and man["n_trainable_encoder_params"] == 0 and man["n_trainable_encoder_blocks"] == 0
    assert d["drift"]["rel"] == [0.0] * 6 and d["cka"]["linear_cka"] == pytest.approx([1.0] * 5)
    # freeze_blocks without the diagnostics: the manifest still carries the realised counts, metrics.json has no new key
    met, man, _ = _run(vit_repo, job_file, tmp_path, "nodiag", freeze_blocks=3)
    assert "layer_diag" not in met and man["freeze_blocks"] == 3 and man["n_trainable_encoder_blocks"] == 1
    assert man["layer_diag"] is False


@requires_torch
def test_default_job_writes_no_layer_keys(job_file, tmp_path):
    from geocv.run import MANIFEST_KEYS, run_job

    out = tmp_path / "plain"
    res = run_job(job_file(make_job("toy", "toy")), out, smoke=True, accelerator="cpu")
    assert res.done
    assert "layer_diag" not in json.loads((out / "metrics.json").read_text())
    assert tuple(json.loads((out / "manifest.json").read_text())) == MANIFEST_KEYS
    assert "freeze_blocks" not in (out / "config_resolved.yaml").read_text()


@requires_torch
def test_layer_diag_on_a_cnn_fails_loudly(job_file, tmp_path):
    from geocv.run import run_job

    res = run_job(job_file(make_job("toy", "toy", layer_diag=True)), tmp_path / "cnn", smoke=True, accelerator="cpu")
    assert not res.done and "ViT" in (res.error or "")
