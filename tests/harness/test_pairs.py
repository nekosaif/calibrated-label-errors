"""configs/model_dataset_pairs.yaml (block N19): band map and rate of the four extension encoders on the
seven extension datasets, read by the harness for the named pairs only and hashed into THEIR config_hash only."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from harness_helpers import ROOT, make_job

from geocv.config import PAIRS_FILE, ConfigError, Job, apply_pair_entry, config_hash, load_yaml, pair_entry, resolve

N19_MODELS = ("prithvi_300m_tl", "resnet50_ssl4eo", "vitl_random", "dinov3_convnext_l")
EXT = ("chesapeake", "cloudsen12", "dfc2020", "enviroatlas", "spacenet2", "kuro_siwo", "openearthmap")
AERIAL = {"chesapeake", "enviroatlas", "spacenet2", "openearthmap"}   # FLAIR-2 rates (the D-block rule)


def _bound_hashes() -> list[tuple[str, str, str]]:
    """(file, model/dataset, hash) of every per-pair config_hash table of a bound queue file."""
    out = []
    for p in sorted((ROOT / "fleet" / "queues").glob("*.resolutions.json")):
        ch = json.loads(p.read_text()).get("config_hash")
        if isinstance(ch, dict):
            out += [(p.name, k, v) for k, v in ch.items()]
    return out


def test_no_bound_config_hash_moves():
    """Every (model, dataset) config_hash a bound queue file carries (D1..D7, N-blocks, S-blocks) is unchanged, except
    the 28 N19 pairs, which no job outside N19 uses (they were filled into the tables but never ran)."""
    used = set()
    for p in (ROOT / "fleet" / "queues").glob("grid*.jsonl"):
        if not p.name.endswith(".remap.jsonl"):
            used |= {f"{j['model']}/{j['dataset']}" for j in map(json.loads, p.read_text().splitlines()) if j["block"] != "N19"}
    n19 = {f"{m}/{d}" for m in N19_MODELS for d in EXT}
    assert not used & n19
    bound = _bound_hashes()
    moved = {k for _f, k, v in bound if config_hash(ROOT, *k.split("/")) != v}
    assert moved <= n19 and len({k for _f, k, _v in bound} - n19) >= 60


@pytest.mark.parametrize("model", N19_MODELS)
@pytest.mark.parametrize("dataset", EXT)
def test_every_pair_resolves_at_its_s_block_rate(model, dataset):
    ov = {"init": "random"} if model == "vitl_random" else {}
    cfg = resolve(Job.from_dict(make_job(model, dataset, **ov)), ROOT, require_artefacts=False)
    pair = pair_entry(ROOT, model, dataset)
    assert cfg.model.bands == [str(b) for b in pair["bands"]] and cfg.model.in_chans == len(pair["bands"])
    ref = "flair2" if dataset in AERIAL else "burn_scars"
    hp = load_yaml(ROOT / "configs" / "models" / f"{model}.yaml")["hparams"]["full"][ref]
    mult = {"flair2": 3.0, "burn_scars": 1.0}[ref] if model == "vitl_random" else 1.0   # S5 picks
    assert cfg.train.lr == pytest.approx(hp["lr"] * mult) and cfg.train.batch_size == hp["batch"]
    assert cfg.overrides.lr_mult == 1.0 and cfg.train.hparam_source.startswith(f"configs/datasets/{dataset}.yaml")
    if model == "resnet50_ssl4eo":   # the ImageNet ResNet-50's band row (S4 rule), channel map from the pair file
        ds = load_yaml(ROOT / "configs" / "datasets" / f"{dataset}.yaml")
        assert cfg.model.bands == ds["bands_per_model"]["resnet50"]
        assert cfg.model.input_adaptation["from_pretrained"] == pair["from_pretrained"]


def test_pair_hash_covers_harness_keys_only(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(ROOT / "configs", root / "configs", ignore=shutil.ignore_patterns("masks", "*.npz"))
    h0 = config_hash(root, "prithvi_300m_tl", "chesapeake")
    core0 = config_hash(root, "dinov3_sat", "chesapeake")
    data = yaml.safe_load((root / PAIRS_FILE).read_text())
    data["pairs"]["prithvi_300m_tl"]["chesapeake"]["note"] = "edited note"
    (root / PAIRS_FILE).write_text(yaml.safe_dump(data))
    assert config_hash(root, "prithvi_300m_tl", "chesapeake") == h0           # documentation key: no re-key
    data["pairs"]["prithvi_300m_tl"]["chesapeake"]["hparams"]["full"]["lr"] = 1e-5
    (root / PAIRS_FILE).write_text(yaml.safe_dump(data))
    assert config_hash(root, "prithvi_300m_tl", "chesapeake") != h0           # rate: new run ids
    assert config_hash(root, "dinov3_sat", "chesapeake") == core0             # another pair never moves
    (root / PAIRS_FILE).unlink()
    assert config_hash(root, "dinov3_sat", "chesapeake") == core0


def test_a_pair_entry_never_overrides_a_yaml_row():
    model = load_yaml(ROOT / "configs" / "models" / "prithvi_300m_tl.yaml")
    ds = load_yaml(ROOT / "configs" / "datasets" / "flair2.yaml")   # flair2 already has a Prithvi band row and rate
    with pytest.raises(ConfigError, match="may only add a pair"):
        apply_pair_entry({"bands": ["red", "green", "blue"], "hparams": {"full": {"lr": 1e-5, "batch": 8}}},
                         model, ds, "prithvi_300m_tl", "flair2")
    ds = load_yaml(ROOT / "configs" / "datasets" / "chesapeake.yaml")
    with pytest.raises(ConfigError, match="not in"):
        apply_pair_entry({"bands": ["swir"], "hparams": {"full": {"lr": 1e-5, "batch": 8}}},
                         dict(model), dict(ds), "prithvi_300m_tl", "chesapeake")
    ssl = load_yaml(ROOT / "configs" / "models" / "resnet50_ssl4eo.yaml")
    with pytest.raises(ConfigError, match="from_pretrained is required"):
        apply_pair_entry({"bands": ["red", "green", "blue"], "hparams": {"full": {"lr": 1e-5, "batch": 8}}},
                         ssl, dict(ds), "resnet50_ssl4eo", "chesapeake")


def test_without_the_pair_file_an_old_worker_fails_loudly(tmp_path):
    """The behaviour of a worker on code or configs older than this change: the job is rejected at resolve time (seconds
    after the claim), it never trains on a guessed band set or rate."""
    root = tmp_path / "repo"
    shutil.copytree(ROOT / "configs", root / "configs", ignore=shutil.ignore_patterns("masks", "*.npz"))
    (root / PAIRS_FILE).unlink()
    for model in N19_MODELS:
        ov = {"init": "random"} if model == "vitl_random" else {}
        with pytest.raises(ConfigError):
            resolve(Job.from_dict(make_job(model, "chesapeake", **ov)), root, require_artefacts=False)
