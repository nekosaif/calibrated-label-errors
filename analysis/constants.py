"""Shared identifiers for the analysis modules (names follow the job schema)."""
from __future__ import annotations

CORE_MODELS = ("dinov3_sat", "dinov3_lvd", "dofa_l", "terramind_l", "resnet50")
GFMS_F2 = ("dofa_l", "terramind_l")
F3_MODELS = ("dinov3_sat", "dofa_l", "terramind_l")
DATASETS = ("burn_scars", "flair2")
NOISE_TYPES = ("shift", "coarse", "boundary", "omission")  # otsu is the Sen1Floods11 stretch type

# GB-2 normalizer bounds: score' = (score - lo) / (hi - lo)
NORMALIZER = {"burn_scars": (0.6498, 0.9017), "flair2": (0.4062, 0.5503)}

# Leaderboard backbone name -> our model id. GB-2's "dinov3_convnext_large" is a different
# architecture from our LVD ViT-L, so DINOv3-LVD has no GB-2 counterpart.
GB2_BACKBONE = {
    "dinov3_vitl16": "dinov3_sat",
    "dofa_large_patch16_224": "dofa_l",
    "terramind_v1_large": "terramind_l",
    "resnet50": "resnet50",
    "prithvi_eo_v2_300_tl": "prithvi_300m_tl",
}

# job.json overrides at their default value do not define an ablation variant.
OVERRIDE_DEFAULTS = {
    "frozen_encoder": False, "train_subset": None, "val_labels": "noisy", "lr_mult": 1.0,
    "bands": None, "max_epochs": 50, "class_weighted": False, "init": "pretrained", "early_stopping": True,
}
OVERRIDES_IGNORED = {"keep_checkpoint"}

MODEL_SHORT = {"dinov3_sat": "SAT", "dinov3_lvd": "LVD", "dofa_l": "DOFA", "terramind_l": "TM",
               "resnet50": "RN", "prithvi_300m_tl": "PRI"}
DATASET_SHORT = {"burn_scars": "burn", "flair2": "flair", "sen1floods11": "sen"}

# Override keys that change the clean model too (own clean runs exist). A noisy run pairs with the
# clean run whose variant keeps only these keys: A3 frozen -> frozen clean, A6 -> random-init clean,
# while noisy-side treatments (val_labels for A5, lr_mult for N2, early_stopping/max_epochs for N3)
# are stripped, so N3 frozen pairs with the A3 frozen clean run and A5 with the main clean run. The N2 runs a matched-rate
# arm reuses (SAT x1/3 -> N6, LVD x1 -> N8; MATCHED_ARMS reused_blocks) pair within their rate instead.
OWN_CLEAN_KEYS = ("frozen_encoder", "init", "bands", "train_subset", "class_weighted", "decoder",
                  "loss")   # decoder: N7; loss: N14, each mitigation loss has its own clean baseline

# Main-grid lr multiplier per (model, dataset) when it is not 1: aggregate.main_lr_mults reads it, never a constant here
# configs/grid.yaml fixes it where the grid does (blocks.d_regrid_lr on every D-block dataset, blocks.n7_regrid_lr
# on the core datasets: the A1 rate the re-grid blocks carry), and the applied lr picks results/decisions/lr_*.json are
# authoritative on the datasets they decide (burn_scars, flair2).

# GPU class as the tables print it. The fleet grew after the freeze (H100 NVL, RTX 5060 Ti, RTX 3080 / 3080 Ti), so a
# name outside the map drops its vendor prefixes instead of reaching a table as 'NVIDIA GeForce RTX 5060 Ti'.
GPU_SHORT = {"NVIDIA RTX PRO 6000 Blackwell Workstation Edition": "RTX PRO 6000", "NVIDIA GeForce RTX 4090": "RTX 4090",
             "NVIDIA GB10": "GB10"}


def gpu_short(name: str) -> str:
    name = str(name)
    return GPU_SHORT.get(name) or name.replace("NVIDIA ", "").replace("GeForce ", "")


# Later blocks.
# N16: matched real-label arms, a synthetic type at the level LM = the label mIoU of that
# dataset's own real pair. N17: hardware control, same-seed replicates of N6-contrast cells on the H100 lane. N18: the
# one-sided operator variants shift_fixed / boundary_dilate at L2 on the core datasets.
LATER_BLOCKS = ("N16", "N17", "N18", "N19", "N20")
MATCHED_LEVEL = "LM"                                   # N16 (src/geocv/config.py LEVELS)
VARIANT_TYPES = {"shift_fixed": "shift", "boundary_dilate": "boundary"}   # N18: variant -> the type it is a version of
HARDWARE_REPLICATE_BLOCK = "N17"
# The switch that lets a later block into the tables. Until its contrasts are written a later
# block is left out exactly like a probe: its runs are in MANIFEST.csv with analysis = False, no existing number can
# move when they land, and completeness.csv does not list the block. Add "N16" / "N18" here once every pool of noisy
# runs they could enter is conditioned on NOISE_TYPES and on the level; from
# then on the fleet DB decides whether they are finished, as for every block (analysis/completeness.py: red until no
# job is pending). N17 must NEVER be added: its runs have the model, dataset, condition, level, variant and seed of
# runs that are already analysed, so the duplicate rule of aggregate.load_runs would replace the originals with them.
LATER_BLOCKS_IN_ANALYSIS: tuple[str, ...] = ("N16", "N18", "N19", "N20")
# N16 and N18 are switched in, through their own statistics only (analysis/later_blocks.py). A switched-in later
# block is analysed, paired and counted by the completeness audit like any block, but aggregate.main writes its paired
# rows to paired_later.csv, never to paired.csv or cells.csv (aggregate.split_later): the level LM and the conditions
# of VARIANT_TYPES therefore cannot reach a pool of an existing statistic, table or figure, whatever
# it selects on. Its pending cells are kept apart in analysis/completeness.py (is_later_cell) for the same reason.
# N17 is read from MANIFEST.csv by later_blocks.hardware_replicates alone.
assert HARDWARE_REPLICATE_BLOCK not in LATER_BLOCKS_IN_ANALYSIS

# N19: the four extension
# encoders (S3..S6's models) on the seven extension datasets with each dataset's D-block design (core 45, real 5 where the
# dataset has a pair, realcov clean 5 on D_REALCOV), UNet, the D blocks' masks. Lowest in the queue. Registered as a later block: analysed and paired, but its paired rows go to
# paired_later.csv (aggregate.split_later), so no existing pool, table or count over paired.csv / cells.csv moves, and
# its pending cells never turn an existing arm red (completeness.is_encoder_extension_cell). The pairs are disjoint from every
# other block: S3..S6 ran these models on DATASETS only, the D blocks ran CORE_MODELS only.
N19_BLOCK = "N19"
N19_MODELS = ("prithvi_300m_tl", "resnet50_ssl4eo", "vitl_random", "dinov3_convnext_l")
N19_DATASETS = ("chesapeake", "cloudsen12", "dfc2020", "enviroatlas", "spacenet2", "kuro_siwo", "openearthmap")
N19_PAIRS_FILE = "configs/later/n19_pairs.json"   # pair flags (in_domain / partial_bands / out_of_domain / no_pretraining)
N19_FLAGS = ("in_domain", "partial_bands", "out_of_domain", "no_pretraining")
assert N19_BLOCK in LATER_BLOCKS_IN_ANALYSIS and not set(N19_MODELS) & set(CORE_MODELS)

# N20: the layer ablation. The
# DINOv3 pair on the core datasets at clean, shift L2 and the dataset's worst L2 type, with the last 6 or 12 of the 24
# transformer blocks trainable (overrides.freeze_blocks 18 / 12), plus reference runs with all blocks trainable and with
# the frozen encoder; every run carries overrides.layer_diag and writes the per-layer diagnostics to metrics.json
# ("layer_diag"). Registered as a later block like N19: analysed and paired, its paired rows go to paired_later.csv
# (aggregate.split_later), so no existing pool, table or count over paired.csv / cells.csv moves. Unlike N19 its cells
# share model and dataset with the frozen grid and differ by the variant only: every N20 variant carries 'layer_diag=true'
# (is_layer_ablation_variant), which no other block has, so no N20 run is a duplicate of an analysed run and its pending
# cells never open an existing arm (completeness). Its noisy runs pair with the clean run of their OWN variant and seed
# (OWN_VARIANT_BLOCKS, aggregate.paired_table): the baseline_variant rule would send them to the main clean run.
N20_BLOCK = "N20"
N20_MODELS = ("dinov3_sat", "dinov3_lvd")
N20_DATASETS = ("burn_scars", "flair2")
N20_CELLS_FILE = "configs/later/n20_cells.json"    # arms, cells and the existing runs each N20 run pairs with by seed
N20_OVERRIDE_KEYS = ("freeze_blocks", "layer_diag")
N20_DEPTH = 24                                       # transformer blocks of the DINOv3 ViT-L/16
N20_METRICS_KEY = "layer_diag"                       # metrics.json key of the per-layer diagnostics (src/geocv/layer_diag.py)
# arm tag (job id suffix) -> trainable transformer blocks; the variant of an arm is n20_variant(model, arm)
N20_ARMS = {"t00": 0, "t06": 6, "t12": 12, "t24": 24}
# Blocks whose noisy runs pair with the clean run of their own variant and seed, whatever the variant holds.
OWN_VARIANT_BLOCKS: tuple[str, ...] = (N20_BLOCK,)
assert N20_BLOCK in LATER_BLOCKS_IN_ANALYSIS and set(N20_MODELS) <= set(CORE_MODELS) and set(N20_DATASETS) <= set(DATASETS)

# Blocks that are never analysed: probes / timing runs, and the later blocks that are not switched in.
EXCLUDED_BLOCKS = ("Q0", *(b for b in LATER_BLOCKS if b not in LATER_BLOCKS_IN_ANALYSIS))

# Planned seeds per cell: cells with fewer are preliminary.
PLANNED_SEEDS = 5

# The design frozen: its blocks, and the levels of its main grid (block A1 on
# DATASETS, variant ''). The later blocks and the extension datasets run after it; whether one of THEM is finished
# is never decided here but read from the fleet DB (analysis/pairing_audit.py completeness, analysis/completeness.py).
CORE_DESIGN_BLOCKS = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "N1", "N2", "N3", "N4", "N5", "N6")
STRETCH_DESIGN_BLOCKS = ("S1", "S2", "S3", "S4", "S5lr", "S5", "S6")
TREATMENT_BLOCKS = ("N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14", "N15")
MAIN_GRID_LEVELS = ("clean", "L1", "L2")

# N6 "matched-lr RQ1": DINOv3-SAT at lr x1/3, the LVD pick, on clean + 4 L2 types x 5 seeds.
# Membership is decided by block: every N6 run, plus the N1 (clean s1) and N2 (worst L2 s1-2) runs at
# the same model and variant that N6 reuses instead of re-running. Their clean baseline is the x1/3
# clean run of the same seed, never the x1 clean run. Family-free sensitivity analysis next to F1.
MATCHED_LR = {"model": "dinov3_sat", "variant": "lr_mult=0.3333", "block": "N6", "reused_blocks": ("N1", "N2")}

# Later blocks.
# N7 second decoder: every core model with overrides.decoder = segformer_mlp (variant DECODER_VARIANT), plus the
# matched-rate arm of the DINOv3 pair under that head (SAT x1/3, LVD x1). N8 matched learning rate for the four models
# that had one rate only: LVD x1 (variant "lr_mult=1", its main arm is the x1/3 pick), DOFA-L / TerraMind-L / ResNet-50
# x1/3 ("lr_mult=0.3333"). A matched-rate arm pairs every noisy run with the clean run of its OWN variant and seed
# (never the main clean run), as N6 does; membership is by block (the arm's block plus the blocks it reuses).
DECODER_VARIANT = "decoder=segformer_mlp"
# Decoder re-grids (N9 / N10 for the Mask2Former and SAM heads; N11, the full Mask2Former head, and N15,
# SAM's pretrained mask decoder): one entry per head, (decoder impl, block, short name suffix, display label). Every head
# has the N7 layout (grid.py DECODER_BLOCKS), and every statistic that loops over DECODERS covers them.
DECODERS = (("segformer_mlp", "N7", "segformer", "SegFormer"),
            ("mask2former_lite", "N9", "m2f", "Mask2Former"),
            ("sam_lite", "N10", "sam", "SAM"),
            ("mask2former_full", "N11", "m2f_full", "Full Mask2Former"),
            ("sam_pretrained", "N15", "sam_pre", "Pretrained SAM"))
# Labels name contrasts ('H5 decoder [<label>]', 'type ranking <label> <type>'): no label may be a prefix of another plus
# a space ("SAM" / "SAM pretrained" would make 'type ranking SAM ' match both heads), hence "Full Mask2Former".
DECODER_VARIANTS = {impl: f"decoder={impl}" for impl, _b, _s, _l in DECODERS}
# Head pairs whose difference isolates one design choice (stats.decoder_contrast 'head pair' rows): N11 - N9 (the
# Hungarian matching set loss and deep supervision of the full head against its lite reduction) and N15 - N10 (SAM's
# pretrained mask decoder against the same architecture trained from scratch). (impl a, impl b, short name, name)
DECODER_PAIRS = (("mask2former_full", "mask2former_lite", "full_vs_lite", "Full - lite Mask2Former"),
                 ("sam_pretrained", "sam_lite", "pretrained_vs_scratch", "Pretrained - scratch SAM"))

# Extension datasets (one D block each; configs/grid.yaml blocks.d_blocks, d_real, d_realcov, d_decoders,
# tests/metrics/test_pairing.py checks these against the grid): (block, dataset, short name, label, real-pair condition
# or None). The tokens are short names (letters only).
EXT_DATASETS = (("D1", "chesapeake", "ches", "Chesapeake", "nlcd"), ("D2", "cloudsen12", "cs12", "CloudSEN12", "s2cloudless"),
                ("D3", "dfc2020", "dfc", "DFC2020", "modis"), ("D4", "enviroatlas", "enva", "EnviroAtlas", "nlcd"),
                ("D5", "spacenet2", "sn2", "SpaceNet 2", None), ("D6", "kuro_siwo", "kuro", "Kuro Siwo", "cems"),
                ("D7", "openearthmap", "oem", "OpenEarthMap", None))
REAL_LEVEL = "REAL"          # level of a real-pair run (grid.yaml blocks.d_real_level), noise_seed 0
# H7 (real against simulated error): the synthetic type a real pair is compared with. The four types of a level
# are calibrated to one label-mIoU target, so the data cannot pick the type; the design fixes "the coarse arm
# nearest to it". The level (L1 / L2) is the one whose target is
# nearest to the pair's measured label mIoU (stats.matched_synthetic_cell).
REAL_MATCHED_TYPE = "coarse"
# Datasets whose real pair covers part of the subset only (grid.yaml d_realcov): the REAL arm trains on the covered
# tiles (overrides.train_subset = realcov, an OWN_CLEAN_KEYS key) and pairs with the clean baseline on the same tiles
# (variant 'train_subset=realcov', 25 cells), never with the full-subset clean run.
REALCOV_VARIANT = "train_subset=realcov"
D_REALCOV = ("kuro_siwo", "dfc2020")   # dfc2020 added later
D_DECODERS = ("segformer_mlp", "mask2former_lite", "sam_lite")   # the D-block 'dec' sub-block, DINOv3 pair only
D_DECODER_MODELS = ("dinov3_sat", "dinov3_lvd")
DATASET_SHORT.update({d: tok for _b, d, tok, _l, _r in EXT_DATASETS})
# N12: the realistic level LR (grid.yaml blocks.n12_level) on the core datasets, every core model at its main
# rate plus the matched-rate arm of the DINOv3 pair; no clean cell of its own (the A1 / N1 / N6 / N8 clean runs).
LR_LEVEL = "LR"
# N13: the F2 seed extension, seeds 6-8 of DOFA-L, TerraMind-L and ResNet-50 on HLS Burn Scars at the A1 settings
# (variant ''), so with N5 (the DINOv3 pair at seeds 6-8) every core model has 8 seeds there and F2 on burn_scars runs on
# them; stats.seed_extension reports the pre-registered 5-seed look next to it. block -> (models, dataset or None = both)
SEED_EXTENSION = {"N5": (("dinov3_sat", "dinov3_lvd"), None), "N13": (("dofa_l", "terramind_l", "resnet50"), "burn_scars")}
# N14: noisy-label mitigation losses on the A1 setting (grid.yaml blocks.n14_losses), variant 'loss=<loss>' with
# its own clean baseline (OWN_CLEAN_KEYS); the contrast is the loss arm's drop minus the cross-entropy drop (A1, variant
# '') of the same model and seed. (overrides.loss, short name, display label)
MITIGATION_LOSSES = (("gce", "gce", "GCE"), ("bootstrap", "boot", "Soft bootstrapping"))

MATCHED_ARMS = (
    MATCHED_LR | {"arm": "N6 matched lr"},
    *[{"arm": f"{block} matched lr", "model": m, "variant": f"decoder={impl};lr_mult={mult}", "block": block, "reused_blocks": ()}
      for impl, block, _s, _l in DECODERS for m, mult in (("dinov3_sat", "0.3333"), ("dinov3_lvd", "1"))],
    # LVD x1 reuses N2's LVD x1 runs (x3 of the x1/3 pick at the worst L2 type, seeds 1-2: grid.py ALIAS_BLOCKS /
    # Grid.n8_aliases drops those N8 cells as the same run_ids), exactly as N6 reuses N2's SAT x1/3 runs:
    # they pair with the LVD x1 clean run of their seed (the A1 x1 pick arm at seed 1, N8 at seed 2), so the two
    # (dinov3_lvd, 'lr_mult=1') worst-type cells have one baseline instead of the x1/3 clean run for seeds 1-2.
    {"arm": "N8 matched lr", "model": "dinov3_lvd", "variant": "lr_mult=1", "block": "N8", "reused_blocks": ("N2",)},
    {"arm": "N8 matched lr", "model": "dofa_l", "variant": "lr_mult=0.3333", "block": "N8", "reused_blocks": ()},
    {"arm": "N8 matched lr", "model": "terramind_l", "variant": "lr_mult=0.3333", "block": "N8", "reused_blocks": ()},
    {"arm": "N8 matched lr", "model": "resnet50", "variant": "lr_mult=0.3333", "block": "N8", "reused_blocks": ()},
    # N12: the matched-rate arm of the DINOv3 pair at the level LR. N12 has no clean cell: its SAT x1/3 runs pair
    # with the SAT x1/3 clean run of the same seed (N1 seed 1, N6 seeds 2-5) and its LVD x1 runs with the LVD x1 clean
    # run (the A1 x1 pick arm seed 1, N8 seeds 2-5); the clean index does not look at the block.
    {"arm": "N12 matched lr", "model": "dinov3_sat", "variant": "lr_mult=0.3333", "block": "N12", "reused_blocks": ()},
    {"arm": "N12 matched lr", "model": "dinov3_lvd", "variant": "lr_mult=1", "block": "N12", "reused_blocks": ()},
    # D1..D7: the 'mlr' sub-block (grid.yaml d_matched: SAT x1/3, LVD x1, clean + 4 L2 types) of each D block
    *[{"arm": f"{block} matched lr", "model": m, "variant": v, "block": block, "reused_blocks": ()}
      for block, *_ in EXT_DATASETS for m, v in (("dinov3_sat", "lr_mult=0.3333"), ("dinov3_lvd", "lr_mult=1"))],
)
# Learning-rate multiplier of every N8 / N6 arm per model, as the tables name them: "One" = x1, "Third" = x1/3. The same
# variants name the two rates of the DINOv3 pair on a D-block dataset (LVD's main arm is x1/3 there too, d_regrid_lr).
# The LVD x1 cells that already exist in A1 (clean s1, the x1 pick arm) and N2 (x3 of the x1/3 pick, worst L2 type,
# seeds 1-2) belong to the N8 LVD arm (reused_blocks above), so paired.csv pairs them within the x1 rate;
# stats.matched_rate_all also re-pairs every rate arm within its own variant and seed from the run table.
RATE_VARIANT = {"One": {"dinov3_sat": "", "dinov3_lvd": "lr_mult=1", "dofa_l": "", "terramind_l": "", "resnet50": ""},
                "Third": {"dinov3_sat": "lr_mult=0.3333", "dinov3_lvd": "", "dofa_l": "lr_mult=0.3333",
                          "terramind_l": "lr_mult=0.3333", "resnet50": "lr_mult=0.3333"}}


def is_later_cell(condition: object, level: object) -> bool:
    """True for a cell only a later block holds: the matched level LM (N16) or a one-sided operator variant (N18)."""
    return str(level) == MATCHED_LEVEL or str(condition) in VARIANT_TYPES


def is_encoder_extension_cell(model: object, dataset: object) -> bool:
    """True for a cell only N19 holds: an extension encoder (N19_MODELS) on an extension dataset (N19_DATASETS)."""
    return str(model) in N19_MODELS and str(dataset) in N19_DATASETS


def is_layer_ablation_variant(variant: object) -> bool:
    """True for a variant only N20 holds: one with an N20 override (every N20 run carries 'layer_diag=true')."""
    parts = {p.split("=")[0] for p in str(variant or "").split(";") if p}
    return bool(parts & set(N20_OVERRIDE_KEYS))


def n20_variant(model: str, arm: str) -> str:
    """Variant (aggregate.variant_key) of an N20 arm: t00 frozen, t06 / t12 partial, t24 all trainable. The matched rate
    x1/3 is DINOv3-LVD's main rate (no lr_mult part) and 'lr_mult=0.3333' for DINOv3-SAT; the frozen arm runs at x1, which
    is 'lr_mult=1' for DINOv3-LVD."""
    lvd = model == "dinov3_lvd"
    if arm == "t00":
        return "frozen_encoder=true;layer_diag=true" + (";lr_mult=1" if lvd else "")
    head = "" if arm == "t24" else f"freeze_blocks={N20_DEPTH - N20_ARMS[arm]};"
    return f"{head}layer_diag=true" + ("" if lvd else ";lr_mult=0.3333")


def n20_cells(repo_root: object = None) -> dict:
    """N20_CELLS_FILE: arms, rates and, per N20 job, the existing all-trainable and frozen
    runs of the same cell and seed; {} when the file is missing."""
    import json
    from pathlib import Path

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    path = root / N20_CELLS_FILE
    return json.loads(path.read_text()) if path.is_file() else {}


def n19_pair_flags(repo_root: object = None) -> dict[tuple[str, str], str]:
    """{(model, dataset): flag} from N19_PAIRS_FILE; empty when the file is missing."""
    import json
    from pathlib import Path

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    path = root / N19_PAIRS_FILE
    if not path.is_file():
        return {}
    return {(e["model"], e["dataset"]): e["flag"] for e in json.loads(path.read_text())["pairs"]}
