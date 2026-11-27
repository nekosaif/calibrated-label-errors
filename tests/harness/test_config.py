"""Config resolution: C4 lr/batch per model x dataset, run_id stability, validation errors, artefact hashing."""

from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

from harness_helpers import ROOT, make_job

from geocv.config import (RUN_ID_OVERRIDE_KEYS, ConfigError, Job, compute_run_id, config_hash, file_sha256,
                          load_yaml, resolve)

# Unrounded GB-2 values: (lr, batch) for full fine-tuning and the frozen-encoder arm (A3).
C4_FULL = {
    ("dinov3_sat", "burn_scars"): (6.82e-5, 16), ("dinov3_sat", "flair2"): (2.017e-5, 32),
    ("dinov3_lvd", "burn_scars"): (6.82e-5, 16), ("dinov3_lvd", "flair2"): (2.017e-5, 32),   # SAT's values; lr_mult picks
    ("dofa_l", "burn_scars"): (1.861e-5, 32), ("dofa_l", "flair2"): (6.89e-6, 8),
    ("terramind_l", "burn_scars"): (7.45e-5, 32), ("terramind_l", "flair2"): (2.157e-5, 32),
    ("resnet50", "burn_scars"): (9.22e-4, 32), ("resnet50", "flair2"): (1.96e-4, 16),
    ("prithvi_300m_tl", "burn_scars"): (8.08e-6, 8), ("prithvi_300m_tl", "flair2"): (2.734e-5, 8),
}
C4_FROZEN = {
    ("dinov3_sat", "burn_scars"): (1.32e-4, 32), ("dinov3_sat", "flair2"): (4.49e-4, 8),
    ("dofa_l", "burn_scars"): (3.63e-5, 16), ("dofa_l", "flair2"): (2.57e-4, 8),
    ("terramind_l", "burn_scars"): (1.07e-4, 16), ("terramind_l", "flair2"): (1.42e-4, 32),
}
RGB = {"burn_scars": ["B04", "B03", "B02"], "flair2": ["red", "green", "blue"]}


def _resolve(job: dict, **kw):
    return resolve(Job.from_dict(job), ROOT, require_artefacts=False, **kw)


@pytest.mark.parametrize("key", sorted(C4_FULL))
def test_c4_full_finetune_lr_batch(key):
    model, dataset = key
    cfg = _resolve(make_job(model, dataset))
    lr, bs = C4_FULL[key]
    assert cfg.train.lr == pytest.approx(lr, rel=1e-9)
    assert cfg.train.base_lr == pytest.approx(lr, rel=1e-9)
    assert cfg.train.batch_size == bs
    assert cfg.train.weight_decay == 0.01
    assert cfg.train.check_val_every_n_epoch == 2 and cfg.train.patience_checks == 5 and cfg.train.max_epochs == 50
    assert cfg.train.hparam_source.endswith(f"hparams.full.{dataset}")


@pytest.mark.parametrize("key", sorted(C4_FROZEN))
def test_c4_frozen_lr_batch(key):
    model, dataset = key
    cfg = _resolve(make_job(model, dataset, frozen_encoder=True))
    lr, bs = C4_FROZEN[key]
    assert cfg.train.lr == pytest.approx(lr, rel=1e-9) and cfg.train.batch_size == bs
    assert cfg.model.frozen_encoder


def test_lr_mult_scales_only_lr():
    cfg = _resolve(make_job("dinov3_lvd", "burn_scars", lr_mult=1 / 3))
    assert cfg.train.lr == pytest.approx(6.82e-5 / 3) and cfg.train.base_lr == pytest.approx(6.82e-5)
    assert cfg.train.batch_size == 16


@pytest.mark.parametrize("dataset", ["burn_scars", "flair2"])
def test_dinov3_is_rgb_only_and_checkpoint_native(dataset):
    for model in ("dinov3_sat", "dinov3_lvd"):
        cfg = _resolve(make_job(model, dataset))
        assert cfg.model.bands == RGB[dataset] and cfg.model.in_chans == 3
        assert cfg.model.normalisation.scheme == "checkpoint_native"
    sat, lvd = _resolve(make_job("dinov3_sat", dataset)), _resolve(make_job("dinov3_lvd", dataset))
    assert sat.model.normalisation.mean == pytest.approx([0.43, 0.411, 0.296])
    assert sat.model.normalisation.std == pytest.approx([0.213, 0.156, 0.143])
    assert lvd.model.normalisation.mean == pytest.approx([0.485, 0.456, 0.406])
    with pytest.raises(ConfigError):
        _resolve(make_job("dinov3_sat", dataset, bands="rgb"))  # redundant override is rejected


def test_band_table_and_rgb_override():
    cfg = _resolve(make_job("dofa_l", "burn_scars"))
    assert cfg.model.bands == ["B02", "B03", "B04", "B8A", "B11", "B12"]
    assert cfg.model.model_band_names == ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
    assert cfg.model.normalisation.scheme == "dataset_zscore" and len(cfg.model.normalisation.mean) == 6
    a7 = _resolve(make_job("dofa_l", "burn_scars", bands="rgb"))
    assert a7.model.bands == ["B04", "B03", "B02"] and a7.model.in_chans == 3 and a7.model.rgb_only_override
    r50 = _resolve(make_job("resnet50", "flair2"))
    assert r50.model.bands == ["red", "green", "blue", "nir", "elevation"] and r50.model.in_chans == 5


def test_dataset_fields():
    burn = _resolve(make_job("resnet50", "burn_scars")).data
    assert (burn.num_classes, burn.ignore_index, burn.tile_size, burn.crop_size, burn.n_tiles_per_axis) == (2, 2, 512, 224, 3)
    flair = _resolve(make_job("resnet50", "flair2")).data
    assert (flair.num_classes, flair.tile_size, flair.crop_size) == (13, 512, 224)
    assert flair.subsets.train_val and flair.subsets.train_val.endswith("flair2_subset_1000_250.json")
    assert len(flair.class_names) == 13


def test_random_init_only_for_resnet50():
    assert _resolve(make_job("resnet50", "burn_scars", init="random")).model.init == "random"
    with pytest.raises(ConfigError):
        _resolve(make_job("dinov3_sat", "burn_scars", init="random"))


def test_invalid_jobs():
    with pytest.raises(ConfigError):
        Job.from_dict(make_job(condition="shift", level="clean"))
    with pytest.raises(ConfigError):
        Job.from_dict(make_job(condition="clean", level="L2"))
    with pytest.raises(ConfigError):
        Job.from_dict(make_job("dinov3_sat", "burn_scars", condition="otsu", level="L2"))
    with pytest.raises(ConfigError):
        Job.from_dict(make_job(val_labels="both"))
    with pytest.raises(ConfigError):
        Job.from_dict({**make_job(), "overrides": {**make_job()["overrides"], "bogus": 1}})
    with pytest.raises(ConfigError):
        _resolve(make_job("no_such_model", "burn_scars"))


def test_val_labels_clean_sets_target():
    cfg = _resolve(make_job("dinov3_sat", "burn_scars", val_labels="clean"))
    assert cfg.train.val_target == "clean"


def test_early_stopping_and_max_epochs_overrides():
    cfg = _resolve(make_job("dinov3_sat", "burn_scars", early_stopping=False, max_epochs=50))
    assert not cfg.train.early_stopping and cfg.train.max_epochs == 50


# ----------------------------------------------------------------------------- run_id


def _grid_run_id(job: dict, cfg_hash: str, mask_sha, subset_sha) -> str:
    """The formula of geocv.grid.Grid.run_id, re-implemented here as the contract."""
    canon = {"model": job["model"], "dataset": job["dataset"], "condition": job["condition"], "level": job["level"],
             "seed": job["seed"], "noise_seed": job["noise_seed"],
             "overrides": {k: job["overrides"][k] for k in sorted(RUN_ID_OVERRIDE_KEYS)},
             "config_hash": cfg_hash, "mask_sha": mask_sha, "subset_sha": subset_sha}
    return hashlib.sha1(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_run_id_matches_grid_formula_and_is_stable():
    job = make_job("dinov3_sat", "burn_scars", keep_checkpoint=True)
    h = config_hash(ROOT, "dinov3_sat", "burn_scars")
    assert compute_run_id(Job.from_dict(job), h, None, None) == _grid_run_id(job, h, None, None)
    assert compute_run_id(Job.from_dict(job), h, "m" * 64, "s" * 64) == _grid_run_id(job, h, "m" * 64, "s" * 64)
    a, b = _resolve(job), _resolve(json.loads(json.dumps(job)))
    assert a.run_id == b.run_id == _grid_run_id(job, h, None, None)
    assert len(a.run_id) == 40
    # keep_checkpoint is not part of the identity; seed and lr_mult are
    assert _resolve({**job, "overrides": {**job["overrides"], "keep_checkpoint": False}}).run_id == a.run_id
    assert _resolve(make_job("dinov3_sat", "burn_scars", seed=2)).run_id != a.run_id
    assert _resolve(make_job("dinov3_sat", "burn_scars", lr_mult=3.0)).run_id != a.run_id


def test_config_hash_changes_with_yaml(tmp_path):
    import shutil

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    h0 = config_hash(tmp_path)
    assert h0 == config_hash(ROOT)
    p = tmp_path / "configs" / "models" / "toy.yaml"
    y = load_yaml(p)
    y["hparams"]["full"]["toy"]["lr"] = 2e-3
    import yaml

    p.write_text(yaml.safe_dump(y))
    assert config_hash(tmp_path) != h0


def test_per_job_config_hash_ignores_unrelated_yamls(tmp_path):
    """The run_id input is the job's own model + dataset YAML: a stretch/toy edit after the design freeze must
    not re-key every core job."""
    import shutil

    import yaml

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    core = config_hash(tmp_path, "dinov3_sat", "burn_scars")
    assert core == config_hash(ROOT, "dinov3_sat", "burn_scars") and len(core) == 40
    assert core != config_hash(tmp_path, "dinov3_sat", "flair2") != config_hash(tmp_path, "dofa_l", "flair2")
    for rel in ("models/toy.yaml", "datasets/sen1floods11.yaml", "models/prithvi_300m_tl.yaml"):
        p = tmp_path / "configs" / rel
        y = load_yaml(p)
        y["_later_marker"] = 1
        p.write_text(yaml.safe_dump(y))
    assert config_hash(tmp_path, "dinov3_sat", "burn_scars") == core
    assert config_hash(tmp_path, "prithvi_300m_tl", "burn_scars") != config_hash(ROOT, "prithvi_300m_tl", "burn_scars")
    p = tmp_path / "configs" / "datasets" / "burn_scars.yaml"
    y = load_yaml(p)
    y["_later_marker"] = 1
    p.write_text(yaml.safe_dump(y))
    assert config_hash(tmp_path, "dinov3_sat", "burn_scars") != core
    with pytest.raises(ValueError):
        config_hash(tmp_path, "dinov3_sat", None)
    with pytest.raises(ConfigError):
        config_hash(tmp_path, "nope", "burn_scars")


def test_grid_jobs_resolve_without_artefacts():
    """Every model x dataset x condition the grid can emit resolves against the shipped YAMLs."""
    for model in ("dinov3_sat", "dinov3_lvd", "dofa_l", "terramind_l", "resnet50", "prithvi_300m_tl"):
        for dataset in ("burn_scars", "flair2", "sen1floods11"):
            for cond, level in (("clean", "clean"), ("shift", "L2"), ("omission", "L1")):
                cfg = _resolve(make_job(model, dataset, condition=cond, level=level))
                assert cfg.noise.condition == cond and cfg.noise.mask_path is None
    assert _resolve(make_job("dinov3_sat", "sen1floods11", condition="otsu", level="L2")).noise.mask_sha is None


# ----------------------------------------------------------------------------- artefacts (toy, needs torch for the mask file)


def test_mask_and_subset_sha_are_file_hashes(toy_masks, job_file):
    pytest.importorskip("torch")
    job = make_job("toy", "toy", condition="shift", level="L2", seed=1, train_subset="clean25")
    cfg = resolve(Job.from_dict(job), ROOT)
    assert cfg.noise.mask_path == str(toy_masks["path"])
    assert cfg.noise.mask_sha == file_sha256(toy_masks["path"])
    assert cfg.subset_sha == file_sha256(ROOT / "configs/datasets/subsets/toy_clean25.txt")
    assert cfg.data.subsets.memcrops_sha == file_sha256(ROOT / "configs/datasets/subsets/toy_memcrops64.json")
    full = resolve(Job.from_dict(make_job("toy", "toy", condition="shift", level="L2", seed=1)), ROOT)
    assert full.subset_sha is None and full.run_id != cfg.run_id
    # a job carrying a wrong mask_sha is refused
    with pytest.raises(ConfigError):
        resolve(Job.from_dict({**job, "mask_sha": "0" * 64}), ROOT)
    # the grid-named file is found first when present
    import shutil

    named = toy_masks["data"] / "masks" / "toy_shift_L2_r1.npz"
    shutil.copy(toy_masks["path"], named)
    toy_masks["path"].unlink()
    assert resolve(Job.from_dict(job), ROOT).noise.mask_path == str(named)
    # a missing realisation is a clear FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve(Job.from_dict(make_job("toy", "toy", condition="shift", level="L2", seed=2)), ROOT)


def test_mask_header_must_match_the_job_cell(toy_masks):
    """A hashes.txt line that maps a cell to another realisation's (or level's) file is refused even
    though the sha matches the bytes: the npz header carries dataset/type/level/noise_seed."""
    pytest.importorskip("torch")
    import shutil

    masks = toy_masks["data"] / "masks"
    # grid-named branch: the r2 name points at the r1 file
    wrong_name = masks / "toy_shift_L2_r2.npz"
    shutil.copy(toy_masks["path"], wrong_name)
    with pytest.raises(ConfigError, match="mask header mismatch"):
        resolve(Job.from_dict(make_job("toy", "toy", condition="shift", level="L2", seed=2)), ROOT)
    wrong_name.unlink()
    # <mask_sha>.npz branch (what a worker has): the job says L1 / seed 2 but the bytes are L2 / r1
    sha = file_sha256(toy_masks["path"])
    direct = masks / f"{sha}.npz"
    shutil.copy(toy_masks["path"], direct)
    toy_masks["path"].unlink()
    with pytest.raises(ConfigError, match="mask header mismatch"):
        resolve(Job.from_dict({**make_job("toy", "toy", condition="shift", level="L1", seed=1), "mask_sha": sha}), ROOT)
    with pytest.raises(ConfigError, match="mask header mismatch"):
        resolve(Job.from_dict({**make_job("toy", "toy", condition="shift", level="L2", seed=2), "mask_sha": sha}), ROOT)
    # the right cell still resolves through the same file
    ok = resolve(Job.from_dict({**make_job("toy", "toy", condition="shift", level="L2", seed=1), "mask_sha": sha}), ROOT)
    assert ok.noise.mask_path == str(direct) and ok.noise.mask_sha == sha


def test_resolved_config_dumps_to_yaml():
    cfg = _resolve(make_job("dofa_l", "flair2", frozen_encoder=True))
    text = cfg.to_yaml()
    assert "model:" in text and "frozen_encoder: true" in text and "lr: " in text
    d = dataclasses.asdict(cfg)
    assert d["train"]["lr"] == pytest.approx(2.57e-4)
