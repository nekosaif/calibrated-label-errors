"""Resolve a fleet ``job.json`` into one fully specified training configuration.

The resolver joins three sources: the job (model, dataset, condition, level,
seed, overrides), ``configs/models/<model>.yaml`` (encoder spec, normalisation,
GB-2 lr/batch per dataset) and ``configs/datasets/<dataset>.yaml`` (classes,
ignore index, tile/crop size, band table, subset lists). The result is a
``ResolvedConfig`` that ``geocv.data``, ``geocv.models`` and ``geocv.train``
consume, and that ``run.py`` dumps verbatim as ``config_resolved.yaml``.

Hashes: ``config_hash`` is the sha1 of the *job's* model YAML and dataset YAML
plus ``HARNESS_VERSION`` (``config_hash(root, model, dataset)``), so editing a
stretch-only or toy YAML after the design freeze never changes the run_id of a core job;
``grid.py bind-masks --config-hash auto`` stores one hash per model/dataset
pair. Without model/dataset the function hashes every YAML (a whole-tree
fingerprint for logs, not a run_id input). ``run_id`` follows the formula in
``geocv.grid`` exactly so both sides agree. ``mask_sha`` and ``subset_sha`` are
the sha256 of the artefact *files* (what ``grid.py bind-masks`` reads from
``configs/hashes.txt``): the mask file is located with the
``artefacts.mask_path`` pattern of ``configs/grid.yaml`` and the subset file is
the 25% list (A4) or the fixed FLAIR-2 list, never the memorisation-crop list.

Pair file (block N19): ``configs/model_dataset_pairs.yaml`` holds the band map, rate and channel map of a
(model, dataset) pair that neither YAML covers (the four extension encoders on the seven extension datasets). Both
YAMLs are config_hash inputs of finished and queued runs, so a pair entry lives in its own file; only the pair it
names reads it and hashes it, and every other pair's config_hash is the same with or without the file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

HARNESS_VERSION = "harness-v1"
REPO_ROOT = Path(__file__).resolve().parents[2]

MODELS = ("dinov3_sat", "dinov3_lvd", "dofa_l", "terramind_l", "resnet50", "prithvi_300m_tl", "resnet50_ssl4eo",
          "vitl_random", "dinov3_convnext_l")
# Extension datasets (blocks D1..D7): chesapeake (D1),
# cloudsen12 (D2), dfc2020 (D3, SEN12MS + DFC2020), enviroatlas (D4), spacenet2 (D5), kuro_siwo (D6), openearthmap (D7).
EXTENSION_DATASETS = ("chesapeake", "cloudsen12", "dfc2020", "enviroatlas", "spacenet2", "kuro_siwo", "openearthmap")
DATASETS = ("burn_scars", "flair2", "sen1floods11") + EXTENSION_DATASETS
# Real weak labels. ``otsu`` (S1) comes from the Sen1Floods11 data itself (source-noisy tile, C20). The extension pairs
# are packed-mask files written by geocv.noise.real_pairs (level REAL, noise_seed 0, one file per dataset and layer):
# condition -> datasets it is defined for.
REAL_LABELS = {"otsu": ("sen1floods11",), "nlcd": ("chesapeake", "enviroatlas"), "s2cloudless": ("cloudsen12",),
               "modis": ("dfc2020",), "cems": ("kuro_siwo",)}
SOURCE_REAL_CONDITIONS = ("otsu",)                 # served by the tile source, no mask file
REAL_CONDITIONS = tuple(REAL_LABELS)
# N18: one-sided variants of the two zero-mean operators (geocv.noise.rng.VARIANT_TYPES);
# mask-file conditions like the four types, level L2.
VARIANT_CONDITIONS = ("shift_fixed", "boundary_dilate")
CONDITIONS = ("clean", "shift", "coarse", "boundary", "omission") + REAL_CONDITIONS + VARIANT_CONDITIONS
# LR (N12): the realistic synthetic level, calibrated to the measured label mIoU of the real pairs (configs/noise/lr_level.json).
# REAL: the level token of a real-pair mask file (REAL_CONDITIONS other than otsu, which stays filed at L2 as S1 does).
# LM (N16): a synthetic level calibrated to the measured label mIoU of that dataset's own real
# pair (configs/noise/real_<dataset>_<condition>.json), so the real and the simulated label are compared at equal quality.
LEVELS = ("clean", "L1", "L2", "LR", "REAL", "LM")
TRAIN_SUBSETS = (None, "clean25", "realcov")   # realcov: the train/val tiles a dataset's real pair covers
VAL_LABELS = ("noisy", "clean")
LOSS_OVERRIDES = ("gce", "bootstrap")   # N14: mitigation losses, geocv.losses; None = cross-entropy
BAND_OVERRIDES = (None, "rgb")
INITS = ("pretrained", "random")
PRECISIONS = ("bf16-mixed", "16-mixed", "32-true")

# N7 segformer_mlp; N9 mask2former_lite and N10 sam_lite (the Mask2Former / SAM heads)
DECODER_OVERRIDES = ("segformer_mlp", "mask2former_lite", "sam_lite", "mask2former_full", "sam_pretrained")   # mask2former_full: N11
# Decoder config per override (resolve): embedding 256 for every encoder. mask2former_lite takes its query count
# from the dataset (decoder_queries): 16 for a binary task (HLS Burn Scars), 32 for FLAIR-2's 13 classes.
DECODER_CFG = {
    "segformer_mlp": {"impl": "segformer_mlp", "channels": [256]},
    "mask2former_lite": {"impl": "mask2former_lite", "channels": [256], "dec_layers": 3, "heads": 8},
    "sam_lite": {"impl": "sam_lite", "channels": [256], "depth": 2, "heads": 8},
    # N11: the full Mask2Former head (Hungarian matching set loss, deep supervision), same width and layer count as N9
    "mask2former_full": {"impl": "mask2former_full", "channels": [256], "dec_layers": 3, "heads": 8},
    # N15: SAM's own mask decoder (ViT-B weights, facebook/sam-vit-base pinned in geocv.models.sam_weights):
    # SAM's 2048-wide MLPs, exact forward (sam_exact), two-way transformer + upscaling + IoU token from SAM, the neck
    # LayerNorm2d at SAM's image-encoder output norm (neck_norm) and fresh per-class mask tokens / hypernetworks
    # (class_init random: SAM's 4 ambiguity-mask tokens are not classes). Chosen from three 8-epoch probes on
    # DINOv3-SAT FLAIR-2 clean s1 (val mIoU at epoch 8: SAM class heads 0.11-0.15, fresh class heads 0.24-0.25).
    "sam_pretrained": {"impl": "sam_pretrained", "channels": [256], "depth": 2, "heads": 8, "mlp_dim": 2048,
                       "neck_norm": True, "class_init": "random"},
}


def decoder_queries(num_classes: int) -> int:
    """Mask2Former-lite query count by task size: 16 for binary, 32 beyond."""
    return 16 if int(num_classes) <= 2 else 32

# Keys of ``overrides`` that enter run_id (mirrors configs/grid.yaml run_id_override_keys).
RUN_ID_OVERRIDE_KEYS = (
    "frozen_encoder", "train_subset", "val_labels", "lr_mult", "bands",
    "max_epochs", "class_weighted", "init", "early_stopping",
)


# Overrides added (N20) that are written out only when set: key -> the unset value.
OPTIONAL_OVERRIDE_DEFAULTS: dict[str, Any] = {"freeze_blocks": None, "layer_diag": False}


class ConfigError(ValueError):
    """A job or YAML field is missing, unknown or inconsistent."""


@dataclass(frozen=True)
class Overrides:
    frozen_encoder: bool = False
    train_subset: str | None = None
    val_labels: str = "noisy"
    lr_mult: float = 1.0
    bands: str | None = None
    max_epochs: int = 50
    class_weighted: bool = False
    init: str = "pretrained"
    early_stopping: bool = True
    keep_checkpoint: bool = False
    # N7 second-decoder re-grid: None keeps the model YAML's decoder (UNet), "segformer_mlp" swaps in the
    # SegFormer all-MLP head; N9 "mask2former_lite", N10 "sam_lite" (DECODER_OVERRIDES). Enters the run_id only
    # when set, so every pre-N7 run_id is unchanged.
    decoder: str | None = None
    # N14 mitigation baselines: None = cross-entropy, "gce" / "bootstrap" (geocv.losses). Enters the run_id
    # only when set, like decoder, so no earlier run_id moves.
    loss: str | None = None
    # N20 layer ablation. freeze_blocks = k freezes the patch embedding,
    # the prefix tokens and the first k transformer blocks of a ViT encoder and fine-tunes blocks k.. and the decoder
    # (geocv.models.segmodel.SegModel.freeze_first_blocks); None = off. layer_diag = True computes the per-layer
    # diagnostics at the end of the run (geocv.layer_diag) and writes them to metrics.json under "layer_diag". Both
    # enter the run_id only when set (like decoder and loss), and ResolvedConfig.to_dict leaves them out when unset, so
    # no earlier run_id, job dict or config_resolved.yaml changes. Code older than this change rejects both keys ("unknown
    # override keys"), so an old worker fails such a job at resolve time and never trains it fully trainable.
    freeze_blocks: int | None = None
    layer_diag: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Overrides":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ConfigError(f"unknown override keys: {sorted(unknown)}")
        ov = cls(**d)
        if ov.train_subset not in TRAIN_SUBSETS:
            raise ConfigError(f"train_subset must be one of {TRAIN_SUBSETS}, got {ov.train_subset!r}")
        if ov.val_labels not in VAL_LABELS:
            raise ConfigError(f"val_labels must be one of {VAL_LABELS}, got {ov.val_labels!r}")
        if ov.bands not in BAND_OVERRIDES:
            raise ConfigError(f"bands override must be one of {BAND_OVERRIDES}, got {ov.bands!r}")
        if ov.init not in INITS:
            raise ConfigError(f"init must be one of {INITS}, got {ov.init!r}")
        if ov.lr_mult <= 0:
            raise ConfigError("lr_mult must be positive")
        if ov.max_epochs < 1:
            raise ConfigError("max_epochs must be >= 1")
        if ov.decoder is not None and ov.decoder not in DECODER_OVERRIDES:
            raise ConfigError(f"decoder override must be one of {DECODER_OVERRIDES} or null, got {ov.decoder!r}")
        if ov.loss is not None and ov.loss not in LOSS_OVERRIDES:
            raise ConfigError(f"loss override must be one of {LOSS_OVERRIDES} or null, got {ov.loss!r}")
        if ov.freeze_blocks is not None:
            if isinstance(ov.freeze_blocks, bool) or not isinstance(ov.freeze_blocks, int) or ov.freeze_blocks < 0:
                raise ConfigError(f"freeze_blocks must be a non-negative integer or null, got {ov.freeze_blocks!r}")
            if ov.frozen_encoder:
                raise ConfigError("freeze_blocks and frozen_encoder are two arms: set one of them")
            if ov.init == "random":
                raise ConfigError("freeze_blocks with random init is not a defined arm")
        if not isinstance(ov.layer_diag, bool):
            raise ConfigError(f"layer_diag must be true or false, got {ov.layer_diag!r}")
        return ov


@dataclass(frozen=True)
class Job:
    job_id: str
    model: str
    dataset: str
    condition: str
    level: str
    seed: int
    noise_seed: int
    overrides: Overrides
    block: str = "SMOKE"
    run_id: str | None = None
    lane: str | None = None
    mask_sha: str | None = None
    subset_sha: str | None = None
    precision: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Job":
        required = ("job_id", "model", "dataset", "condition", "level", "seed")
        missing = [k for k in required if k not in d]
        if missing:
            raise ConfigError(f"job.json is missing {missing}")
        job = cls(
            job_id=str(d["job_id"]),
            model=str(d["model"]),
            dataset=str(d["dataset"]),
            condition=str(d["condition"]),
            level=str(d["level"]),
            seed=int(d["seed"]),
            noise_seed=int(d.get("noise_seed", d["seed"])),
            overrides=Overrides.from_dict(d.get("overrides")),
            block=str(d.get("block", "SMOKE")),
            run_id=d.get("run_id") or None,
            lane=d.get("lane"),
            mask_sha=d.get("mask_sha") or None,
            subset_sha=d.get("subset_sha") or None,
            precision=d.get("precision") or None,
        )
        if job.condition not in CONDITIONS:
            raise ConfigError(f"condition must be one of {CONDITIONS}, got {job.condition!r}")
        if job.level not in LEVELS:
            raise ConfigError(f"level must be one of {LEVELS}, got {job.level!r}")
        if job.condition == "clean" and job.level != "clean":
            raise ConfigError("condition 'clean' requires level 'clean'")
        if job.condition not in ("clean", "otsu") and job.level == "clean":
            raise ConfigError(f"condition {job.condition!r} requires level L1, L2, LR, LM or REAL")
        if job.condition in REAL_LABELS and job.dataset not in REAL_LABELS[job.condition]:
            raise ConfigError(f"condition {job.condition!r} is only defined for {REAL_LABELS[job.condition]} (C20 / D blocks)")
        if (job.level == "REAL") != (job.condition in REAL_CONDITIONS and job.condition not in SOURCE_REAL_CONDITIONS):
            raise ConfigError("level REAL is for (and only for) a real-pair mask condition; otsu is filed at L2 (S1)")
        if job.precision is not None and job.precision not in PRECISIONS:
            raise ConfigError(f"precision must be one of {PRECISIONS}, got {job.precision!r}")
        return job

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Job":
        with open(path) as f:
            return cls.from_dict(json.load(f))


@dataclass(frozen=True)
class EncoderSpec:
    registry: str                      # timm | terratorch | toy
    id: str
    kwargs: dict[str, Any]
    feature_format: str                # nchw | tokens | tokens_cls
    embed_dims: list[int]
    pyramid: str                       # learned | none
    band_kwarg: dict[str, Any]         # how band names reach the constructor (see models/encoders.py)
    select_indices: list[int] | None = None
    fixed_rgb: bool = False            # DINOv3: RGB only regardless of the dataset band set
    forward_method: str = "forward"    # e.g. forward_features for PrithviViT (its forward applies MAE masking)
    pretrained_weights: dict[str, Any] | None = None   # external checkpoint (torchgeo enum) loaded after build
    # Depthwise convs get a contiguous (NCHW) input (dinov3_convnext_l): on the GB10 (cuDNN 9.24, cu130) the
    # timm ConvNeXt conv_dw on its channels_last LayerNorm2d output fails with CUDNN_STATUS_BAD_PARAM.
    contiguous_dwconv: bool = False


@dataclass(frozen=True)
class NormalisationSpec:
    scheme: str                        # dataset_zscore | checkpoint_native | none
    mean: list[float]
    std: list[float]
    divisor: list[float]
    source: str


@dataclass(frozen=True)
class ModelConfig:
    name: str
    encoder: EncoderSpec
    decoder: dict[str, Any]
    bands: list[str]                   # dataset band names, in input order
    model_band_names: list[str]        # names the wavelength/band-conditioned encoders know
    in_chans: int
    normalisation: NormalisationSpec
    init: str
    frozen_encoder: bool
    rgb_only_override: bool
    dataset_name: str = ""             # lets band-conditioned encoders pick a per-dataset modality (TerraMind S2L1C)
    # Channel-selection first-conv adaptation (resnet50_ssl4eo): {"scheme", "pretrained_bands",
    # "from_pretrained"}; from_pretrained[i] is the checkpoint band input channel i copies (None = random).
    input_adaptation: dict[str, Any] | None = None


@dataclass(frozen=True)
class SubsetFiles:
    train_val: str | None              # FLAIR-2 fixed 1000/250 list; None = whole split
    clean25: str                       # 25% train subset list (A4)
    memcrops: str                      # fixed 64-crop memorisation subset
    boundary_d_px: int
    memcrops_sha: str | None = None    # sha256 of the memcrops file (diagnostic only, not in run_id)
    realcov: str | None = None         # train/val ids covered by the dataset's real pair (subsets.realcov; Kuro Siwo)


@dataclass(frozen=True)
class DataConfig:
    name: str
    source: str                        # geobench_v2 | sen1floods11 | chips | toy
    root: str
    masks_dir: str
    num_classes: int
    ignore_index: int
    class_names: list[str]
    tile_size: int
    crop_size: int
    n_tiles_per_axis: int
    resolution_m: float
    subsets: SubsetFiles
    source_kwargs: dict[str, Any]
    eval_batch_size: int
    num_workers: int


@dataclass(frozen=True)
class TrainConfig:
    lr: float
    base_lr: float
    batch_size: int
    weight_decay: float
    max_epochs: int
    check_val_every_n_epoch: int
    patience_checks: int
    early_stopping: bool
    precision: str
    lr_schedule: dict[str, Any]
    class_weighted: bool
    val_target: str                    # noisy | clean : which val labels drive stopping/selection
    hparam_source: str


@dataclass(frozen=True)
class NoiseConfig:
    condition: str
    level: str
    noise_seed: int
    mask_sha: str | None
    mask_path: str | None


@dataclass(frozen=True)
class ResolvedConfig:
    job_id: str
    block: str
    model_name: str
    dataset_name: str
    seed: int
    lane: str | None
    run_id: str
    run_id_job: str | None
    config_hash: str
    subset_sha: str | None
    harness_version: str
    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    noise: NoiseConfig
    overrides: Overrides
    keep_checkpoint: bool
    smoke: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # N20: the two layer-ablation overrides appear only when set, so the config_resolved.yaml of every
        # other job keeps the keys it had before them.
        for key, unset in OPTIONAL_OVERRIDE_DEFAULTS.items():
            if d["overrides"].get(key) == unset and type(d["overrides"].get(key)) is type(unset):
                d["overrides"].pop(key)
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)


# ----------------------------------------------------------------------------- hashing


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must hold a mapping")
    return data


def config_hash(repo_root: Path = REPO_ROOT, model: str | None = None, dataset: str | None = None) -> str:
    """sha1 over HARNESS_VERSION and the YAMLs a job depends on (canonical form).

    With ``model`` and ``dataset``: exactly ``configs/models/<model>.yaml`` and
    ``configs/datasets/<dataset>.yaml`` (the run_id input). With neither: every model and
    dataset YAML (whole-tree fingerprint). Giving only one of the two is an error.
    """
    if (model is None) != (dataset is None):
        raise ValueError("config_hash needs both model and dataset, or neither")
    h = hashlib.sha1()
    h.update(HARNESS_VERSION.encode())
    if model is not None and dataset is not None:
        files = [repo_root / "configs" / "models" / f"{model}.yaml",
                 repo_root / "configs" / "datasets" / f"{dataset}.yaml"]
        for p in files:
            if not p.is_file():
                raise ConfigError(f"config_hash: {p} does not exist")
            h.update(p.parent.name.encode() + b"/" + p.name.encode())
            h.update(_canonical(load_yaml(p)))
        pair = pair_entry(repo_root, model, dataset)
        if pair is not None:   # only a pair named in the pair file; no other pair's hash moves
            h.update(f"{PAIRS_FILE}:{model}/{dataset}".encode())
            h.update(_canonical({k: pair[k] for k in PAIR_HARNESS_KEYS if k in pair}))
        return h.hexdigest()
    for sub in ("models", "datasets"):
        d = repo_root / "configs" / sub
        for p in sorted(d.glob("*.yaml")) if d.is_dir() else []:
            h.update(p.name.encode())
            h.update(_canonical(load_yaml(p)))
    return h.hexdigest()


# ----------------------------------------------------------------------------- pair file (block N19)

PAIRS_FILE = "configs/model_dataset_pairs.yaml"
# The keys of a pair entry the harness reads (and config_hash hashes). Every other key (flag, note, rate_source, ...) is
# documentation, so editing
# a note never moves a run id.
PAIR_HARNESS_KEYS = ("bands", "from_pretrained", "hparams", "band_kwarg")
PAIR_DOC_KEYS = ("flag", "note", "rate_source")


def pair_entry(repo_root: Path, model: str, dataset: str) -> dict[str, Any] | None:
    """The entry ``pairs.<model>.<dataset>`` of the pair file, or None (no file, or the pair is not named)."""
    path = Path(repo_root) / PAIRS_FILE
    if not path.is_file():
        return None
    data = load_yaml(path)
    entry = ((data.get("pairs") or {}).get(model) or {}).get(dataset)
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise ConfigError(f"{PAIRS_FILE}: pairs.{model}.{dataset} must be a mapping")
    return entry


def apply_pair_entry(pair: dict[str, Any], model_y: dict[str, Any], ds_y: dict[str, Any], model: str,
                     dataset: str) -> None:
    """Merge a pair entry into the in-memory model and dataset YAMLs, as if the pair's rows were written there.

    Refuses a pair that either YAML already covers (band row, rate, channel map or band kwarg): the pair file only adds
    pairs, it never overrides a row a finished run was trained with."""
    where = f"{PAIRS_FILE}: pairs.{model}.{dataset}"
    unknown = sorted(set(pair) - set(PAIR_HARNESS_KEYS) - set(PAIR_DOC_KEYS))
    if unknown:
        raise ConfigError(f"{where}: unexpected keys {unknown}")
    if "bands" not in pair or not pair["bands"]:
        raise ConfigError(f"{where}: needs a non-empty bands list")
    if "hparams" not in pair or "full" not in (pair["hparams"] or {}):
        raise ConfigError(f"{where}: needs hparams.full (lr, batch)")
    clash = []
    if model in (ds_y.get("bands_per_model") or {}):
        clash.append(f"configs/datasets/{dataset}.yaml bands_per_model.{model}")
    for key in ("full", "frozen"):
        if dataset in ((model_y.get("hparams") or {}).get(key) or {}):
            clash.append(f"configs/models/{model}.yaml hparams.{key}.{dataset}")
        if model in (((ds_y.get("hparams") or {}).get(key)) or {}):
            clash.append(f"configs/datasets/{dataset}.yaml hparams.{key}.{model}")
    if model in (ds_y.get("encoder_band_kwarg") or {}):
        clash.append(f"configs/datasets/{dataset}.yaml encoder_band_kwarg.{model}")
    ia = model_y.get("input_adaptation")
    if ia and dataset in (ia.get("by_dataset") or {}):
        clash.append(f"configs/models/{model}.yaml input_adaptation.by_dataset.{dataset}")
    if clash:
        raise ConfigError(f"{where} duplicates {', '.join(clash)}; a pair entry may only add a pair")
    if bool(ia) != ("from_pretrained" in pair):
        raise ConfigError(f"{where}: from_pretrained is required exactly for models with input_adaptation "
                          f"({model} {'has' if ia else 'has none'})")
    bands = [str(b) for b in pair["bands"]]
    unknown_bands = [b for b in bands if b not in (ds_y.get("all_bands") or bands)]
    if unknown_bands:
        raise ConfigError(f"{where}: bands {unknown_bands} not in configs/datasets/{dataset}.yaml all_bands")
    if (model_y.get("encoder") or {}).get("fixed_rgb") and bands != [str(b) for b in ds_y.get("rgb_bands") or []]:
        raise ConfigError(f"{where}: {model} reads the dataset's rgb_bands {ds_y.get('rgb_bands')}; bands must equal them")
    ds_y["bands_per_model"] = {**(ds_y.get("bands_per_model") or {}), model: bands}
    hp = {k: dict(v or {}) for k, v in (ds_y.get("hparams") or {}).items()}
    for key, entry in (pair.get("hparams") or {}).items():
        hp.setdefault(key, {})[model] = dict(entry)
    ds_y["hparams"] = hp
    if pair.get("band_kwarg"):
        ds_y["encoder_band_kwarg"] = {**(ds_y.get("encoder_band_kwarg") or {}), model: dict(pair["band_kwarg"])}
    if ia:
        by_ds = dict(ia.get("by_dataset") or {})
        by_ds[dataset] = {"bands": bands, "from_pretrained": list(pair["from_pretrained"])}
        model_y["input_adaptation"] = {**ia, "by_dataset": by_ds}


def compute_run_id(job: Job, cfg_hash: str, mask_sha: str | None, subset_sha: str | None) -> str:
    """Identical to ``geocv.grid.Grid.run_id`` so the grid and the harness agree."""
    ov = asdict(job.overrides)
    canon = {
        "model": job.model, "dataset": job.dataset, "condition": job.condition,
        "level": job.level, "seed": job.seed, "noise_seed": job.noise_seed,
        "overrides": {k: ov[k] for k in sorted(RUN_ID_OVERRIDE_KEYS)},
        "config_hash": cfg_hash, "mask_sha": mask_sha, "subset_sha": subset_sha,
    }
    if ov.get("decoder") is not None:   # N7 / N9 / N10 only; absent for every earlier run so their ids are stable
        canon["overrides"]["decoder"] = ov["decoder"]
    if ov.get("loss") is not None:      # N14 only, same rule
        canon["overrides"]["loss"] = ov["loss"]
    if ov.get("freeze_blocks") is not None:   # N20 only, same rule
        canon["overrides"]["freeze_blocks"] = ov["freeze_blocks"]
    if ov.get("layer_diag"):                   # N20 only: the diagnostics run is its own run directory
        canon["overrides"]["layer_diag"] = True
    return hashlib.sha1(_canonical(canon)).hexdigest()


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- resolution helpers


def data_root() -> Path:
    return Path(os.environ.get("GEOCV_DATA", str(Path.home() / "data" / "geocv")))


def masks_root(root: Path) -> Path:
    """Where packed masks live: ``$GEOCV_MASKS`` (exported by the fleet agent) else ``<GEOCV_DATA>/masks``."""
    env = os.environ.get("GEOCV_MASKS")
    return Path(env).expanduser() if env else root / "masks"


def is_gb10() -> bool:
    return platform.machine() == "aarch64"


def default_precision(job: Job) -> str:
    if job.precision is not None:
        if job.precision == "16-mixed" and is_gb10():
            raise ConfigError("fp16 is never used on the GB10")
        return job.precision
    return "bf16-mixed"


def _resolve_path(p: str | None, repo_root: Path) -> str | None:
    if p is None:
        return None
    path = Path(os.path.expanduser(p))
    if not path.is_absolute():
        path = repo_root / path
    return str(path)


def _band_table(ds: dict[str, Any], model_name: str, rgb_override: bool, fixed_rgb: bool,
                model: dict[str, Any] | None = None) -> list[str]:
    """Bands a model receives: the dataset's C23 table, else the model YAML's ``input_adaptation``.

    The model-YAML fallback lets a model added after the design freeze declare its bands without editing a dataset
    YAML, which is a config_hash input of every existing model's jobs on that dataset.
    """
    table = ds.get("bands_per_model") or {}
    adapt = _adaptation_entry(model or {}, ds["name"])
    if adapt is not None and rgb_override:
        raise ConfigError(f"bands override 'rgb' is not defined for {model_name} (input_adaptation selects its own bands)")
    if rgb_override or fixed_rgb:
        bands = ds.get("rgb_bands")
        if not bands:
            raise ConfigError(f"dataset {ds['name']} has no rgb_bands entry")
        return list(bands)
    if model_name not in table and adapt is not None:
        return [str(b) for b in adapt["bands"]]
    if model_name not in table:
        raise ConfigError(
            f"dataset {ds['name']} has no bands_per_model entry for {model_name!r}; "
            "fill the C23 band table in configs/datasets/<dataset>.yaml"
        )
    return list(table[model_name])


INPUT_ADAPTATION_SCHEMES = ("select_pretrained_channels",)


def _adaptation_entry(model: dict[str, Any], dataset: str) -> dict[str, Any] | None:
    ia = model.get("input_adaptation")
    if not ia:
        return None
    entry = (ia.get("by_dataset") or {}).get(dataset)
    if entry is None:
        raise ConfigError(f"model {model.get('name')}: input_adaptation.by_dataset has no entry for {dataset!r}")
    return entry


def _input_adaptation(model: dict[str, Any], dataset: str, bands: list[str]) -> dict[str, Any] | None:
    """Validated channel map for the first conv, or None for models without ``input_adaptation``."""
    ia = model.get("input_adaptation")
    if not ia:
        return None
    scheme = str(ia.get("scheme", ""))
    if scheme not in INPUT_ADAPTATION_SCHEMES:
        raise ConfigError(f"model {model['name']}: unknown input_adaptation.scheme {scheme!r}")
    pre = [str(b) for b in ia.get("pretrained_bands") or []]
    if not pre or len(set(pre)) != len(pre):
        raise ConfigError(f"model {model['name']}: input_adaptation.pretrained_bands must be a non-empty unique list")
    entry = _adaptation_entry(model, dataset)
    assert entry is not None
    src = [None if b is None else str(b) for b in entry.get("from_pretrained") or []]
    if [str(b) for b in entry.get("bands") or []] != bands:
        raise ConfigError(f"model {model['name']}: input_adaptation.by_dataset.{dataset}.bands "
                          f"{entry.get('bands')} differs from the resolved band list {bands}")
    if len(src) != len(bands):
        raise ConfigError(f"model {model['name']}: from_pretrained for {dataset} has {len(src)} entries, "
                          f"{len(bands)} bands")
    unknown = [b for b in src if b is not None and b not in pre]
    if unknown:
        raise ConfigError(f"model {model['name']}: from_pretrained bands {unknown} not in pretrained_bands {pre}")
    used = [b for b in src if b is not None]
    if len(set(used)) != len(used):
        raise ConfigError(f"model {model['name']}: from_pretrained for {dataset} repeats a pretrained band")
    return {"scheme": scheme, "pretrained_bands": pre, "from_pretrained": src}


def _normalisation(model: dict[str, Any], ds: dict[str, Any], bands: list[str]) -> NormalisationSpec:
    norm = model.get("normalisation") or {"scheme": "dataset_zscore"}
    scheme = norm.get("scheme", "dataset_zscore")
    divisors = ds.get("band_divisor") or {}
    div = [float(divisors.get(b, 1.0)) for b in bands]
    if scheme == "dataset_zscore":
        stats = ds.get("dataset_stats") or {}
        means, stds = stats.get("mean") or {}, stats.get("std") or {}
        missing = [b for b in bands if b not in means or b not in stds]
        if missing:
            raise ConfigError(f"dataset {ds['name']} has no z-score stats for bands {missing}")
        return NormalisationSpec(scheme, [float(means[b]) for b in bands], [float(stds[b]) for b in bands],
                                 [1.0] * len(bands), f"dataset_stats:{ds['name']}")
    if scheme == "checkpoint_native":
        mean, std = norm.get("mean"), norm.get("std")
        if not mean or not std or len(mean) != len(bands) or len(std) != len(bands):
            raise ConfigError(
                f"model {model['name']}: checkpoint_native normalisation needs mean/std of length "
                f"{len(bands)} (bands {bands}), got {mean} / {std}"
            )
        return NormalisationSpec(scheme, [float(x) for x in mean], [float(x) for x in std], div,
                                 str(norm.get("source", "model yaml")))
    if scheme == "none":
        return NormalisationSpec(scheme, [0.0] * len(bands), [1.0] * len(bands), div, "none")
    raise ConfigError(f"unknown normalisation scheme {scheme!r}")


def _hparams(model: dict[str, Any], dataset: str, frozen: bool, ds: dict[str, Any] | None = None) -> tuple[float, int, str]:
    """lr / batch from the model YAML, else from the dataset YAML's ``hparams.<key>.<model>`` table.

    The dataset-YAML fallback (extension datasets D1..D7) lets a dataset added after the design freeze declare its
    rates without editing a model YAML, which is a config_hash input of every finished run of that model.
    """
    key = "frozen" if frozen else "full"
    table = (model.get("hparams") or {}).get(key) or {}
    if dataset in table:
        entry = table[dataset]
        return float(entry["lr"]), int(entry["batch"]), f"configs/models/{model['name']}.yaml:hparams.{key}.{dataset}"
    entry = (((ds or {}).get("hparams") or {}).get(key) or {}).get(model["name"])
    if entry is None:
        raise ConfigError(
            f"model {model['name']} has no {key} lr/batch for dataset {dataset!r} in configs/models/"
            f"{model['name']}.yaml nor in configs/datasets/{dataset}.yaml"
        )
    return float(entry["lr"]), int(entry["batch"]), f"configs/datasets/{dataset}.yaml:hparams.{key}.{model['name']}"


def _encoder_spec(model: dict[str, Any], ds: dict[str, Any] | None = None) -> EncoderSpec:
    """Encoder spec of the model YAML. ``ds["encoder_band_kwarg"][model]`` (extension datasets) merges into
    ``encoder.band_kwarg`` so a dataset can name e.g. TerraMind's modality (S1GRD for Kuro Siwo) without editing the
    model YAML, which is a config_hash input of every finished run of that model."""
    enc = model.get("encoder")
    if not enc:
        raise ConfigError(f"model {model['name']} has no encoder section")
    for k in ("registry", "id", "feature_format", "embed_dims", "pyramid"):
        if k not in enc:
            raise ConfigError(f"model {model['name']}: encoder.{k} missing")
    band_kwarg = dict(enc.get("band_kwarg") or {"style": "none"})
    band_kwarg.update(dict(((ds or {}).get("encoder_band_kwarg") or {}).get(model["name"]) or {}))
    return EncoderSpec(
        registry=str(enc["registry"]), id=str(enc["id"]), kwargs=dict(enc.get("kwargs") or {}),
        feature_format=str(enc["feature_format"]), embed_dims=[int(x) for x in enc["embed_dims"]],
        pyramid=str(enc["pyramid"]), band_kwarg=band_kwarg,
        select_indices=list(enc["select_indices"]) if enc.get("select_indices") else None,
        fixed_rgb=bool(enc.get("fixed_rgb", False)),
        forward_method=str(enc.get("forward_method", "forward")),
        pretrained_weights=dict(enc["pretrained_weights"]) if enc.get("pretrained_weights") else None,
        contiguous_dwconv=bool(enc.get("contiguous_dwconv", False)),
    )


DEFAULT_MASK_PATTERN = "masks/{dataset}_{type}_{level}_r{noise_seed}.npz"


def mask_pattern(repo_root: Path = REPO_ROOT) -> str:
    """``artefacts.mask_path`` from configs/grid.yaml (the grid's naming), else the default."""
    grid = repo_root / "configs" / "grid.yaml"
    if grid.is_file():
        pat = ((load_yaml(grid).get("artefacts") or {}).get("mask_path"))
        if pat:
            return str(pat)
    return DEFAULT_MASK_PATTERN


def mask_file_name(job: Job, repo_root: Path = REPO_ROOT) -> str:
    """File name (relative to GEOCV_DATA) of the mask realisation a job trains on."""
    return mask_pattern(repo_root).format(dataset=job.dataset, type=job.condition, level=job.level,
                                          noise_seed=job.noise_seed)


def _mask_by_header(job: Job, masks_dir: Path) -> Path | None:
    """The one mask file under ``masks_dir`` whose header matches (dataset, type, level, noise_seed)."""
    if not masks_dir.is_dir():
        return None
    from geocv.noise.pack import PackedMasks

    hits: list[Path] = []
    seen: set[Path] = set()
    for p in sorted(masks_dir.glob("*.npz")):
        real = p.resolve()
        if real in seen:  # the grid-named symlink and its <file_sha>.npz target are one file
            continue
        seen.add(real)
        try:
            pm = PackedMasks.open(p)
        except (ValueError, OSError, KeyError):
            continue
        h = pm.header
        pm.close()
        if (h.get("dataset"), h.get("type"), h.get("level")) == (job.dataset, job.condition, job.level) \
                and int(h.get("noise_seed") or -1) == job.noise_seed:
            hits.append(p)
    if len(hits) > 1:
        raise ConfigError(f"several mask files match {job.dataset} {job.condition} {job.level} r{job.noise_seed}: {hits}")
    return hits[0] if hits else None


def check_mask_header(path: Path, job: Job) -> dict[str, Any]:
    """Open the npz header and require (dataset, type, level, noise_seed) == the job's cell.

    The sha in the job binds bytes, not identity: a wrong ``configs/hashes.txt`` line would
    otherwise train on another realisation or level while run_id and manifest look consistent
    (D-7 pairing). One header read is cheap.
    """
    from geocv.noise.pack import PackedMasks

    try:
        pm = PackedMasks.open(path)
    except (ValueError, OSError, KeyError) as exc:
        raise ConfigError(f"mask file {path} is not a packed-masks npz: {exc}") from exc
    try:
        h = dict(pm.header)
    finally:
        pm.close()
    got = (h.get("dataset"), h.get("type"), h.get("level"), int(h.get("noise_seed") if h.get("noise_seed") is not None else -1))
    want = (job.dataset, job.condition, job.level, job.noise_seed)
    if got != want:
        raise ConfigError(
            f"mask header mismatch for {path}: file is (dataset, type, level, noise_seed)={got}, "
            f"job needs {want}; fix the configs/hashes.txt line for this cell and re-run bind-masks"
        )
    return h


def _locate_mask(job: Job, data_root: Path, repo_root: Path) -> tuple[Path, str]:
    """(path, sha256) of the job's mask file, whose header must match the job's cell.

    Looks for the grid-named file first; if the job carries ``mask_sha`` it must match
    that file's sha256, otherwise ``<masks_dir>/<mask_sha>.npz`` or any file with that
    sha256 under the masks dir is accepted (the fleet's GET /artifacts/masks/<sha>.npz form).
    Whatever branch finds the file, ``check_mask_header`` then verifies dataset/type/level/
    noise_seed.
    """
    path, sha = _find_mask(job, data_root, repo_root)
    check_mask_header(path, job)
    return path, sha


def _find_mask(job: Job, data_root: Path, repo_root: Path) -> tuple[Path, str]:
    named = data_root / mask_file_name(job, repo_root)
    masks_dir = masks_root(data_root)
    if named.is_file():
        sha = file_sha256(named)
        if job.mask_sha and job.mask_sha != sha:
            raise ConfigError(f"mask_sha mismatch: job says {job.mask_sha}, {named} hashes to {sha}")
        return named, sha
    if job.mask_sha:
        direct = masks_dir / f"{job.mask_sha}.npz"
        if direct.is_file():
            return direct, file_sha256(direct)
        if masks_dir.is_dir():
            for p in sorted(masks_dir.glob("*.npz")):
                if file_sha256(p) == job.mask_sha:
                    return p, job.mask_sha
    # geocv.noise.pack names files <payload_sha>.npz: match on the header instead.
    hit = _mask_by_header(job, masks_dir)
    if hit is not None:
        sha = file_sha256(hit)
        if job.mask_sha and job.mask_sha != sha:
            raise ConfigError(f"mask_sha mismatch: job says {job.mask_sha}, {hit} hashes to {sha}")
        return hit, sha
    raise FileNotFoundError(
        f"no mask file {named} (nor one named/hashing to job.mask_sha={job.mask_sha}); masks are generated "
        "once on the master (P6): pull GET /artifacts/masks/<mask_sha>.npz or rsync ~/data/geocv/masks/ first"
    )


# ----------------------------------------------------------------------------- main entry


def resolve(job: Job, repo_root: Path = REPO_ROOT, *, smoke: bool = False,
            require_artefacts: bool = True) -> ResolvedConfig:
    """Resolve ``job`` against the YAMLs under ``repo_root/configs``.

    ``require_artefacts=False`` skips the existence checks on mask and subset files
    (used by tests and by the grid's dry runs); training always requires them.
    """
    model_path = repo_root / "configs" / "models" / f"{job.model}.yaml"
    ds_path = repo_root / "configs" / "datasets" / f"{job.dataset}.yaml"
    if not model_path.is_file():
        raise ConfigError(f"unknown model {job.model!r}: {model_path} does not exist")
    if not ds_path.is_file():
        raise ConfigError(f"unknown dataset {job.dataset!r}: {ds_path} does not exist")
    model_y = load_yaml(model_path)
    ds_y = load_yaml(ds_path)
    model_y.setdefault("name", job.model)
    ds_y.setdefault("name", job.dataset)
    pair = pair_entry(repo_root, job.model, job.dataset)
    if pair is not None:   # (N19): a pair neither YAML covers; also a config_hash input of that pair only
        apply_pair_entry(pair, model_y, ds_y, job.model, job.dataset)
    ov = job.overrides

    enc = _encoder_spec(model_y, ds_y)
    rgb_override = ov.bands == "rgb"
    if rgb_override and enc.fixed_rgb:
        raise ConfigError(f"bands override 'rgb' is redundant for {job.model} (already RGB only)")
    bands = _band_table(ds_y, job.model, rgb_override, enc.fixed_rgb, model_y)
    adaptation = _input_adaptation(model_y, job.dataset, bands)
    if enc.pretrained_weights and adaptation is None:
        raise ConfigError(f"model {job.model}: encoder.pretrained_weights needs an input_adaptation channel map")
    names_map = ds_y.get("model_band_names") or {}
    model_band_names = [str(names_map.get(b, b)) for b in bands]
    norm = _normalisation(model_y, ds_y, bands)
    if ov.init == "random" and not model_y.get("allow_random_init", False):
        raise ConfigError(f"init 'random' is only defined for models with allow_random_init (A6: resnet50), not {job.model}")
    if model_y.get("random_init_only", False) and ov.init != "random":
        # vitl_random (S5): its encoder id has no pretrained tag; init: pretrained would pull timm's default one
        raise ConfigError(f"model {job.model} is random-init only (random_init_only); the job needs overrides.init: random")
    if ov.frozen_encoder and ov.init == "random":
        raise ConfigError("frozen_encoder with random init is not a defined arm")
    decoder_cfg = dict(model_y.get("decoder") or {"impl": "terratorch_unet", "channels": [512, 256, 128, 64]})
    if ov.decoder is not None:
        # N7: SegFormer all-MLP head, embedding width 256 for ViT-L / ConvNeXt-L / ResNet-50 alike (Xie et al. 2021 B2-B5);
        # N9 / N10: the query-based heads at the same width, Mask2Former-lite with the dataset's query count.
        decoder_cfg = {k: (list(v) if isinstance(v, list) else v) for k, v in DECODER_CFG[ov.decoder].items()}
        if ov.decoder in ("mask2former_lite", "mask2former_full"):
            decoder_cfg["num_queries"] = decoder_queries(int(ds_y["num_classes"]))
    model_cfg = ModelConfig(
        name=job.model, encoder=enc, decoder=decoder_cfg,
        bands=bands, model_band_names=model_band_names, in_chans=len(bands), normalisation=norm,
        init=ov.init, frozen_encoder=ov.frozen_encoder, rgb_only_override=rgb_override, dataset_name=job.dataset,
        input_adaptation=adaptation,
    )

    # dataset
    root = data_root()
    ds_root = ds_y.get("root")
    ds_root = str(root / job.dataset) if ds_root is None else _resolve_path(str(ds_root).replace("${GEOCV_DATA}", str(root)), repo_root)
    masks_dir = str(masks_root(root))
    sub_y = ds_y.get("subsets") or {}
    for k in ("clean25", "memcrops"):
        if k not in sub_y:
            raise ConfigError(f"dataset {job.dataset}: subsets.{k} missing in {ds_path}")
    def _sub(key: str) -> str:
        return str(sub_y[key]).replace("${GEOCV_DATA}", str(root))

    train_val = _resolve_path(_sub("train_val"), repo_root) if sub_y.get("train_val") else None
    clean25 = _resolve_path(_sub("clean25"), repo_root)
    memcrops = _resolve_path(_sub("memcrops"), repo_root)
    # subsets.realcov, else the grid's artefact path (configs/grid.yaml artefacts.subset_paths.realcov): DFC2020 got its
    # list after D3 runs had finished, and a dataset YAML edit would move every D3 run id (config_hash).
    if sub_y.get("realcov"):
        realcov = _resolve_path(_sub("realcov"), repo_root)
    elif ov.train_subset == "realcov":
        realcov = str(Path(repo_root) / "configs" / "datasets" / "subsets" / f"{job.dataset}_realcov.json")
    else:
        realcov = None
    # The one list that enters run_id (grid.py artefact_shas): the A4 list, the real-pair coverage list, else the
    # fixed 1000/250 list.
    run_id_list = (clean25 if ov.train_subset == "clean25" else realcov if ov.train_subset == "realcov"
                   else train_val)
    needed = [p for p in (train_val, clean25 if ov.train_subset == "clean25" else None,
                          realcov if ov.train_subset == "realcov" else None, memcrops) if p]
    subset_sha: str | None = None
    memcrops_sha: str | None = None
    if require_artefacts:
        missing = [p for p in needed if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"subset list(s) missing: {missing}. Generate them once on the master with "
                "`python -m geocv.data.subsets <flair2|clean25|memcrops> ...` (P6) and ship them; "
                "they are never regenerated per host."
            )
        memcrops_sha = file_sha256(memcrops)
        if run_id_list:
            subset_sha = file_sha256(run_id_list)
            if job.subset_sha and job.subset_sha != subset_sha:
                raise ConfigError(f"subset_sha mismatch: job says {job.subset_sha}, {run_id_list} hashes to {subset_sha}")
    elif job.subset_sha:
        subset_sha = job.subset_sha
    subsets = SubsetFiles(train_val=train_val, clean25=clean25, memcrops=memcrops,
                          boundary_d_px=int(ds_y.get("boundary_d_px", 3)), memcrops_sha=memcrops_sha, realcov=realcov)

    num_workers = int(os.environ.get("GEOCV_NUM_WORKERS", ds_y.get("num_workers", 4)))
    data_cfg = DataConfig(
        name=job.dataset, source=str(ds_y.get("source", "geobench_v2")), root=ds_root, masks_dir=masks_dir,
        num_classes=int(ds_y["num_classes"]), ignore_index=int(ds_y["ignore_index"]),
        class_names=[str(c) for c in ds_y.get("class_names") or range(int(ds_y["num_classes"]))],
        tile_size=int(ds_y.get("tile_size", 512)), crop_size=int(ds_y.get("crop_size", 224)),
        n_tiles_per_axis=int(ds_y.get("n_tiles_per_axis", 3)), resolution_m=float(ds_y.get("resolution_m", 0.0)),
        subsets=subsets, source_kwargs=dict(ds_y.get("source_kwargs") or {}),
        eval_batch_size=int(ds_y.get("eval_batch_size", 8)), num_workers=num_workers,
    )

    # noise
    mask_sha, mask_path = job.mask_sha, None
    if job.condition in ("clean", "otsu"):
        if mask_sha is not None:
            raise ConfigError(f"condition {job.condition!r} takes no mask_sha")
    elif require_artefacts:
        p, mask_sha = _locate_mask(job, root, repo_root)
        mask_path = str(p)
    noise_cfg = NoiseConfig(job.condition, job.level, job.noise_seed, mask_sha, mask_path)

    # training
    base_lr, batch, src = _hparams(model_y, job.dataset, ov.frozen_encoder, ds_y)
    sched = dict(model_y.get("lr_schedule") or ds_y.get("lr_schedule") or {"type": "cosine", "warmup_epochs": 1, "min_lr_ratio": 0.0})
    train_cfg = TrainConfig(
        lr=base_lr * ov.lr_mult, base_lr=base_lr, batch_size=batch,
        weight_decay=float(model_y.get("weight_decay", 0.01)), max_epochs=ov.max_epochs,
        check_val_every_n_epoch=2, patience_checks=5, early_stopping=ov.early_stopping,
        precision=default_precision(job), lr_schedule=sched, class_weighted=ov.class_weighted,
        val_target=ov.val_labels, hparam_source=src,
    )

    cfg_hash = config_hash(repo_root, job.model, job.dataset)
    run_id = compute_run_id(job, cfg_hash, mask_sha, subset_sha)
    return ResolvedConfig(
        job_id=job.job_id, block=job.block, model_name=job.model, dataset_name=job.dataset, seed=job.seed,
        lane=job.lane, run_id=run_id, run_id_job=job.run_id, config_hash=cfg_hash, subset_sha=subset_sha,
        harness_version=HARNESS_VERSION, model=model_cfg, data=data_cfg, train=train_cfg, noise=noise_cfg,
        overrides=ov, keep_checkpoint=ov.keep_checkpoint, smoke=smoke,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Resolve a job.json or print the config hash.")
    ap.add_argument("--job", help="job.json to resolve and print as YAML")
    ap.add_argument("--hash", action="store_true",
                    help="print config_hash: with --model/--dataset the run_id input of that pair, with --job the "
                         "job's, alone the whole-tree fingerprint")
    ap.add_argument("--model")
    ap.add_argument("--dataset")
    ap.add_argument("--no-artefacts", action="store_true", help="do not require mask/subset files to exist")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    a = ap.parse_args(argv)
    root = Path(a.repo_root)
    if a.hash:
        if a.job:
            j = Job.load(a.job)
            print(config_hash(root, j.model, j.dataset))
        else:
            print(config_hash(root, a.model, a.dataset))
        return 0
    if not a.job:
        ap.error("--job or --hash required")
    cfg = resolve(Job.load(a.job), root, require_artefacts=not a.no_artefacts)
    print(cfg.to_yaml())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
