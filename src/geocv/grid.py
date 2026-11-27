"""Run-grid generator for the GeoCV study.

Produces every job of the plan (core 3384 cells incl. N6 added later, the later blocks N7 550 / N8 200
N9 550 / N10 550 added later and N11 550 / N12 280 added later, stretch 474 incl. S4/S5lr/S5/S6
conditional N5 60, extension D1..D7 3100 added later) as ``jobs.jsonl``
in the job schema of the harness.  The grid is a pure function of
``configs/grid.yaml`` and a small *resolutions* record (worst-noise ranking, lr picks,
artefact hashes, config hash) that is kept next to the jobs file as
``<jobs>.resolutions.json``.  Every ``resolve-*``/``bind-masks`` command updates that record,
regenerates the grid, carries statuses over by ``job_id`` and appends an
``old_run_id -> new_run_id`` mapping to ``<jobs>.remap.jsonl``.

Usage::

    python src/geocv/grid.py generate --out jobs.jsonl [--lane model=lane ...] [--block S4 ...] (S5 file: --block S5lr --block S5)
        (a NEW block file next to grid.jsonl takes grid.jsonl's worst / lr_picks resolutions, so its run_ids and
        its N6 / N8 aliases match the live grid; e.g. --block N6 --out fleet/queues/grid_n6.jsonl, --block N7 ...)
    python src/geocv/grid.py summary  [--jobs jobs.jsonl]
    python src/geocv/grid.py validate --jobs jobs.jsonl
    python src/geocv/grid.py resolve-worst --jobs jobs.jsonl --type shift [--second omission] [--dataset burn_scars]
    python src/geocv/grid.py resolve-lr    --jobs jobs.jsonl --model dinov3_lvd --lr-mult 3 [--dataset flair2]
    python src/geocv/grid.py bind-masks    --jobs jobs.jsonl configs/hashes.txt [--config-hash auto|<sha>] [--allow-missing]

Job identity: ``run_id = sha1(canonical JSON of model, dataset, condition, level, seed,
noise_seed, overrides[run_id_override_keys], config_hash, mask_sha, subset_sha)``.  Until
``bind-masks`` runs, ``mask_sha``/``subset_sha`` are ``null`` and ``config_hash`` is the
placeholder from grid.yaml, so every run_id changes once when the artefacts exist.
``config_hash`` is per model/dataset pair (``geocv.config.config_hash(root, model, dataset)``;
``bind-masks --config-hash auto`` fills the table), so a later edit of an unrelated YAML
re-keys only the jobs that read it.  Both shas
are also carried as (nullable) job fields ``mask_sha`` / ``subset_sha``: the agent fetches
``/artifacts/masks/<mask_sha>.npz`` by them and the harness verifies its local artefacts.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "grid.yaml"

JOB_KEYS = (
    "job_id", "run_id", "block", "model", "dataset", "condition", "level", "seed",
    "noise_seed", "overrides", "lane", "priority", "depends_on", "est_minutes", "status",
    "mask_sha", "subset_sha",
)
STATUSES = ("queued", "claimed", "running", "uploading", "done", "failed", "cancelled", "held")
# Statuses that belong to a job that has left the queue; regeneration never overwrites them.
STICKY_STATUSES = ("claimed", "running", "uploading", "done", "failed")
# LR = the realistic level of N12 (calibrated to the measured real-pair label mIoU), REAL = a real-pair mask file.
LEVELS = ("clean", "L1", "L2", "LR", "REAL")
CORE_BLOCKS = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "N1", "N2", "N3", "N4", "N6", "N7", "N8", "N9", "N10",
               "N11", "N12", "N13", "N14", "N15")   # N6 added later; N7/N8; N9/N10; N11/N12; N13-N15
STRETCH_BLOCKS = ("S1", "S2", "S3", "S4", "S5lr", "S5", "S6")   # S4-S6 added later
CONDITIONAL_BLOCKS = ("N5",)
# Extension blocks: one per extension dataset (blocks.d_blocks).
EXTENSION_BLOCKS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7")
ALL_BLOCKS = CORE_BLOCKS + STRETCH_BLOCKS + CONDITIONAL_BLOCKS + EXTENSION_BLOCKS
# Blocks queued in the reverse cut order. Their jobs never sit inside a seed block.
# N6 has its own queue tail (queue.tails.N6, after the A1 work) but is core and never cut: not listed.
# N7 / N8 and N9 / N10 (the other two decoder heads) are core too, queued as
# index tails (queue.tails.N8 < N7 < N9 < N10): not listed.
TAIL_OF_BLOCK = {"A7": "X5", "N4": "X5", "N3": "X4", "S1": "X3", "S2": "X2", "S3": "X1", "N5": "X0", "S4": "X00",
                 "S5lr": "X000", "S5": "X000", "S6": "X0000"}
JOB_ID_RE = re.compile(r"^[a-z0-9][A-Za-z0-9.-]*$")   # e.g. a1-sat-burn-shift-L2-s3
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
# Blocks whose cells may be existing runs of other blocks (same run_id): no second job is written, the analysis
# takes the existing run. N6 (SAT x1/3 clean s1 = N1, worst-L2 s1-2 = N2) and N8 (LVD x1 clean s1 = the A1 x1 pick
# arm, LVD x1 at the worst L2 type s1-2 = N2 x3 of the x1/3 pick).
ALIAS_BLOCKS = ("N6", "N8")
# Blocks queued by an index tail (priority = queue.tails[block] + enumeration position), outside the seed-block tiers.
INDEX_TAIL_BLOCKS = ("N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14", "N15") + EXTENSION_BLOCKS
# Blocks whose lr_mult is fixed in grid.yaml (never scaled by an lr pick, no depends_on on the pick arms).
FIXED_LR_BLOCKS = ("N6", "N7", "N8", "N9", "N10", "N11", "N12", "N14", "N15") + EXTENSION_BLOCKS
# Decoder re-grid blocks (the N7 layout with another head): block -> (grid.yaml blocks key of the decoder impl, job tag).
DECODER_BLOCKS = {"N7": ("n7_decoder", "segf"), "N9": ("n9_decoder", "m2f"), "N10": ("n10_decoder", "sam"),
                  "N11": ("n11_decoder", "m2ff"), "N15": ("n15_decoder", "samp")}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# --------------------------------------------------------------------------- config


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    required = ("models", "datasets", "noise_types", "levels", "seeds", "lanes", "queue",
                "overrides_default", "run_id_override_keys", "blocks", "placeholders",
                "lr_mults", "expected_counts", "expected_totals", "artefacts")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"grid.yaml is missing keys: {missing}")
    return cfg


def parse_mult(text: str | int | float | Fraction) -> Fraction:
    """'1/3' -> Fraction(1, 3); 3 -> Fraction(3)."""
    if isinstance(text, Fraction):
        return text
    if isinstance(text, (int, float)):
        return Fraction(text).limit_denominator(1000)
    return Fraction(text.strip())


def mult_float(fr: Fraction) -> float:
    return float(round(fr, 4))


def mult_tag(fr: Fraction) -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    return f"{float(fr):.2f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- resolutions


@dataclass
class Resolutions:
    """Everything that is unknown at generation time and gets filled in later."""

    worst: dict[str, list[str]] = field(default_factory=dict)      # dataset -> ranked types (len 1..4)
    lr_picks: dict[str, str] = field(default_factory=dict)          # "model/dataset" -> fraction text
    hashes: dict[str, str] = field(default_factory=dict)            # artefact path -> sha256
    # Overrides grid.yaml config_hash: one sha for everything, or {"model/dataset": sha} (bind-masks --config-hash auto).
    config_hash: str | dict[str, str] | None = None
    hashes_source: str | None = None
    # Restrict the jobs file to these blocks (generate --block; e.g. grid_s4.jsonl). None = the whole grid.
    blocks: list[str] | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"worst": self.worst, "lr_picks": self.lr_picks, "hashes": self.hashes,
                               "config_hash": self.config_hash, "hashes_source": self.hashes_source}
        if self.blocks is not None:   # omitted for the full grid, so its resolutions file keeps its old shape
            out["blocks"] = list(self.blocks)
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Resolutions":
        ch = data.get("config_hash")
        return cls(worst=dict(data.get("worst", {})), lr_picks=dict(data.get("lr_picks", {})),
                   hashes=dict(data.get("hashes", {})), config_hash=dict(ch) if isinstance(ch, dict) else ch,
                   hashes_source=data.get("hashes_source"),
                   blocks=list(data["blocks"]) if data.get("blocks") is not None else None)

    @classmethod
    def load(cls, path: Path) -> "Resolutions":
        if not path.exists():
            return cls()
        with open(path, encoding="utf-8") as fh:
            return cls.from_json(json.load(fh))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def worst_type(self, dataset: str, rank: int) -> str | None:
        ranking = self.worst.get(dataset, [])
        return ranking[rank - 1] if len(ranking) >= rank else None

    def least_harmful(self, dataset: str, noise_types: Iterable[str]) -> set[str]:
        """C11 ranks 3-4: known once ranks 1-2 are set (the other two types)."""
        ranking = self.worst.get(dataset, [])
        if len(ranking) < 2:
            return set()
        return set(noise_types) - set(ranking[:2])

    def lr_pick(self, model: str, dataset: str) -> Fraction | None:
        text = self.lr_picks.get(f"{model}/{dataset}")
        return parse_mult(text) if text is not None else None


def resolutions_path(jobs_path: Path) -> Path:
    return jobs_path.with_name(jobs_path.name + ".resolutions.json")


def remap_path(jobs_path: Path) -> Path:
    return jobs_path.with_name(jobs_path.name + ".remap.jsonl")


# --------------------------------------------------------------------------- job specs


@dataclass
class Spec:
    """One job before lane, timing, priority and run_id are attached."""

    block: str
    model: str
    dataset: str
    condition: str          # concrete type, "clean", "otsu", or a placeholder
    level: str
    seed: int
    overrides: dict[str, Any]
    id_tags: tuple[str, ...] = ()          # extra job_id suffixes (stable across resolutions)
    id_condition: str | None = None        # job_id token for the condition when it differs
    tier: tuple[Any, ...] = ("seed", 1, "clean")
    is_pick: bool = False                  # lr-pick arm (wins run_id collisions)
    depends_on: list[str] = field(default_factory=list)
    held: bool = False
    base_lr_mult: Fraction = Fraction(1)
    lr_pick_key: str | None = None         # "model/dataset" whose pick scales lr_mult
    noise_seed: int | None = None


class Grid:
    """Enumerates the design from grid.yaml plus a Resolutions record."""

    def __init__(self, cfg: dict[str, Any], res: Resolutions | None = None,
                 lane_overrides: dict[str, str] | None = None) -> None:
        self.cfg = cfg
        self.res = res or Resolutions()
        self.lane_overrides = dict(lane_overrides or {})
        self.types: list[str] = list(cfg["noise_types"])
        self.levels: list[str] = list(cfg["levels"])
        self.seeds: list[int] = [int(s) for s in cfg["seeds"]]
        self.core_models: list[str] = list(cfg["models"]["core"])
        self.core_datasets: list[str] = list(cfg["datasets"]["core"])
        self.b = cfg["blocks"]
        self.ph_worst: str = cfg["placeholders"]["worst"]
        self.ph_worst2: str = cfg["placeholders"]["worst2"]
        self.defaults: dict[str, Any] = dict(cfg["overrides_default"])
        # block -> {job_id -> the existing job_id with the same run_id}; filled by build (see _drop_aliases)
        self.aliases: dict[str, dict[str, str]] = {b: {} for b in ALIAS_BLOCKS}
        for key in ("A2", "A3", "A4", "A5", "A6", "A7", "N1", "N2", "N3", "N4", "N5", "S1", "S2", "S3", "S4",
                    "S5lr", "S5", "S6", "N6", "N7", "N8", "N9", "N10"):
            assert key in ALL_BLOCKS
        self._check_config()

    @property
    def n6_aliases(self) -> dict[str, str]:
        """N6 job_id -> existing (N1/N2) job_id with the same run_id (kept for the callers)."""
        return self.aliases["N6"]

    @property
    def n8_aliases(self) -> dict[str, str]:
        """N8 job_id -> existing (A1 x1 pick arm / N2 x3) job_id with the same run_id."""
        return self.aliases["N8"]

    # ---- helpers

    def _check_config(self) -> None:
        if set(self.cfg["lanes"]["minutes"]) < set(self.cfg["lanes"]["by_model"].values()) | {self.cfg["lanes"]["default"]}:
            raise ValueError("every lane in lanes.by_model/default needs a lanes.minutes row")
        for m in self.core_models + list(self.cfg["models"]["stretch"]):
            if m not in self.cfg["models"]["short"]:
                raise ValueError(f"models.short lacks {m}")
        for d in list(self.cfg["datasets"].get("extension") or []):
            if d not in self.cfg["datasets"]["short"]:
                raise ValueError(f"datasets.short lacks {d}")
        bad = set(self.cfg["run_id_override_keys"]) - set(self.defaults)
        if bad:
            raise ValueError(f"run_id_override_keys not in overrides_default: {bad}")

    def ov(self, **changes: Any) -> dict[str, Any]:
        out = dict(self.defaults)
        for k, v in changes.items():
            if k not in out:
                raise KeyError(f"unknown override {k}")
            out[k] = v
        if out.get("decoder") is None:   # N7 / N9 / N10 key is absent from every pre-N7 job dict (keeps grid.jsonl byte-stable)
            out.pop("decoder", None)
        if out.get("loss") is None:      # N14 key, same rule
            out.pop("loss", None)
        return out

    def lane_of(self, model: str) -> str:
        lanes = self.cfg["lanes"]
        return self.lane_overrides.get(model) or lanes["by_model"].get(model) or lanes["default"]

    def worst_condition(self, dataset: str, rank: int) -> tuple[str, bool]:
        """(condition, is_placeholder) for C11 rank 1 or 2 on a dataset."""
        resolved = self.res.worst_type(dataset, rank)
        if resolved is not None:
            return resolved, False
        return (self.ph_worst if rank == 1 else self.ph_worst2), True

    def est_minutes(self, spec: Spec, lane: str) -> int:
        lanes = self.cfg["lanes"]
        table = lanes["minutes"][lane]
        ext = (lanes.get("extension_minutes") or {}).get(lane) or {}   # extension datasets: fitted ViT-L minutes
        if spec.dataset not in table and spec.dataset not in ext:
            raise KeyError(f"lanes.minutes[{lane}] has no entry for {spec.dataset}")
        f = lanes["factors"]
        est = float(table[spec.dataset]) if spec.dataset in table else float(ext[spec.dataset])
        # S5/S6: measured lane minutes for the models listed in measured_models; other jobs keep the row
        measured = (lanes.get("measured_minutes") or {}).get(lane) or {}
        uses_measured = spec.model in (lanes.get("measured_models") or []) or spec.block in (lanes.get("measured_blocks") or [])
        if uses_measured and spec.dataset in measured:   # measured_blocks: N6, N7 / N8
            est = float(measured[spec.dataset])
        dec = spec.overrides.get("decoder")              # decoder cost factor (mask2former_full 1.3 until its probe)
        if dec is not None and dec in (lanes.get("decoder_factors") or {}):
            est *= float(lanes["decoder_factors"][dec])
        # N7 / N8: the measured per-model factor of the lane (timing_measured.yaml factors_measured) replaces the
        # Measured factor for measured jobs only; every other job keeps lanes.factors, so no existing est_minutes moves.
        mf = ((lanes.get("measured_factors") or {}).get(lane) or {}) if uses_measured else {}
        if spec.model in mf:
            est *= float(mf[spec.model])
        elif spec.model in f:
            est *= float(f[spec.model])
        if spec.overrides["frozen_encoder"]:
            est *= float(f["frozen"])
        if spec.overrides["train_subset"] == "clean25":
            est *= float(f["subset25"])
        elif spec.overrides["train_subset"] == "realcov":
            est *= float(f.get("subset_realcov", f["subset25"]))
        if not spec.overrides["early_stopping"]:
            est *= float(f["fixed_epochs"])
        return max(1, int(round(max(float(table["min"]), est))))

    def priority(self, spec: Spec, est: int) -> int:
        q = self.cfg["queue"]
        rank = 99 - min(99, est)
        kind = spec.tier[0]
        if kind == "seed":
            _, seed, sub = spec.tier
            tier, first_seed = self.b7_tier(sub, int(seed))
            return int(q["tiers"][tier]) + (int(seed) - first_seed) * int(q["seed_step"]) + rank
        if kind == "index":   # N7 / N8, N9 / N10: the block's enumeration order, one priority step per cell
            _, tail, idx = spec.tier
            return int(q["tails"][tail]) + int(idx)
        _, tail, seed_pos, sub_idx, n_subs = spec.tier
        return int(q["tails"][tail]) + int(seed_pos) * 100 * int(n_subs) + int(sub_idx) * 100 + rank

    @staticmethod
    def b7_tier(sub: str, seed: int) -> tuple[str, int]:
        """(tier name in queue.tiers, first seed of that tier) for a seed-block sub-tier, queue.tiers table."""
        if sub == "clean":
            return ("T0_clean", 1) if seed == 1 else ("T1_clean", 2)
        if sub == "L2":
            if seed == 1:
                return "T1_L2", 1
            return ("T2_L2", 2) if seed <= 3 else ("T3_L2", 4)
        if sub == "L1":
            return ("T2_L1", 1) if seed <= 3 else ("T3_L1", 4)
        if sub == "ablation":
            return "T2_ablation", 1
        raise KeyError(f"unknown sub-tier {sub!r}")

    def job_id(self, spec: Spec) -> str:
        short_m = self.cfg["models"]["short"][spec.model]
        short_d = self.cfg["datasets"]["short"][spec.dataset]
        cond = spec.id_condition or spec.condition
        parts = [spec.block.lower(), short_m, short_d, cond]
        if spec.level != "clean" and spec.condition != "clean":
            parts.append(spec.level)
        parts.append(f"s{spec.seed}")
        parts.extend(spec.id_tags)
        return "-".join(parts)

    def artefact_shas(self, job: dict[str, Any]) -> tuple[str | None, str | None]:
        art = self.cfg["artefacts"]
        mask_sha = None
        if self.mask_file_cell(job):
            path = art["mask_path"].format(dataset=job["dataset"], type=job["condition"],
                                           level=job["level"], noise_seed=job["noise_seed"])
            mask_sha = self.res.hashes.get(path)
        subset_sha = None
        if job["overrides"]["train_subset"] == "clean25":
            subset_sha = self.res.hashes.get(art["subset_paths"]["clean25"].format(dataset=job["dataset"]))
        elif job["overrides"]["train_subset"] == "realcov":
            subset_sha = self.res.hashes.get(art["subset_paths"]["realcov"].format(dataset=job["dataset"]))
        elif job["dataset"] == "flair2":
            subset_sha = self.res.hashes.get(art["subset_paths"]["flair2_full"])
        elif job["dataset"] in (art["subset_paths"].get("full_by_dataset") or {}):   # extension GB-2 datasets
            subset_sha = self.res.hashes.get(art["subset_paths"]["full_by_dataset"][job["dataset"]])
        return mask_sha, subset_sha

    def real_conditions(self) -> set[str]:
        """Real-pair conditions of the extension datasets (blocks.d_real values; mask-file conditions at level REAL)."""
        return set((self.b.get("d_real") or {}).values())

    def mask_file_cell(self, job: dict[str, Any]) -> bool:
        """Whether the cell trains on a packed mask file: a synthetic type at L1 / L2 / LR, or a real pair at REAL."""
        if job["condition"] in self.types and job["level"] in ("L1", "L2", "LR"):
            return True
        return job["condition"] in self.real_conditions() and job["level"] == str(self.b.get("d_real_level", "REAL"))

    def artefact_paths(self, job: dict[str, Any]) -> list[str]:
        """Artefact paths a concrete (non-placeholder) job needs from hashes.txt."""
        art = self.cfg["artefacts"]
        paths: list[str] = []
        if self.mask_file_cell(job):
            paths.append(art["mask_path"].format(dataset=job["dataset"], type=job["condition"],
                                                 level=job["level"], noise_seed=job["noise_seed"]))
        if job["overrides"]["train_subset"] == "clean25":
            paths.append(art["subset_paths"]["clean25"].format(dataset=job["dataset"]))
        elif job["overrides"]["train_subset"] == "realcov":
            paths.append(art["subset_paths"]["realcov"].format(dataset=job["dataset"]))
        elif job["dataset"] == "flair2":
            paths.append(art["subset_paths"]["flair2_full"])
        elif job["dataset"] in (art["subset_paths"].get("full_by_dataset") or {}):
            paths.append(art["subset_paths"]["full_by_dataset"][job["dataset"]])
        return paths

    def config_hash(self, model: str | None = None, dataset: str | None = None) -> str:
        """The frozen harness config hash for a (model, dataset) pair, or the single/placeholder value."""
        ch = self.res.config_hash
        if isinstance(ch, dict):
            key = f"{model}/{dataset}"
            if key not in ch:
                raise KeyError(f"resolutions.config_hash has no entry for {key}; re-run bind-masks --config-hash auto")
            return ch[key]
        return ch or str(self.cfg["config_hash"])

    def run_id(self, job: dict[str, Any], mask_sha: str | None, subset_sha: str | None) -> str:
        keys = self.cfg["run_id_override_keys"]
        canon = {
            "model": job["model"], "dataset": job["dataset"], "condition": job["condition"],
            "level": job["level"], "seed": job["seed"], "noise_seed": job["noise_seed"],
            "overrides": {k: job["overrides"][k] for k in sorted(keys)},
            "config_hash": self.config_hash(job["model"], job["dataset"]), "mask_sha": mask_sha,
            "subset_sha": subset_sha,
        }
        if job["overrides"].get("decoder") is not None:   # N7 / N9 / N10 only (mirrors geocv.config.compute_run_id)
            canon["overrides"]["decoder"] = job["overrides"]["decoder"]
        if job["overrides"].get("loss") is not None:      # N14 only, same rule
            canon["overrides"]["loss"] = job["overrides"]["loss"]
        payload = json.dumps(canon, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    # ---- block enumerators (each documents its count)

    def gen_a1(self) -> list[Spec]:
        """A1 main grid: 5 models x 2 datasets x 9 conditions x 5 seeds = 450."""
        out: list[Spec] = []
        for s in self.seeds:
            for m in self.core_models:
                for d in self.core_datasets:
                    out.append(Spec("A1", m, d, "clean", "clean", s,
                                    self.ov(keep_checkpoint=(s == 1)), tier=("seed", s, "clean")))
                    for lvl in self.levels:
                        for t in self.types:
                            keep = s == 1 and lvl == "L2" and self.res.worst_type(d, 1) == t
                            tier: tuple[Any, ...] = ("seed", s, lvl)
                            if lvl == "L1" and t in self.res.least_harmful(d, self.types):
                                tier = ("tail", "X6", s - 1, 0, 1)
                            out.append(Spec("A1", m, d, t, lvl, s, self.ov(keep_checkpoint=keep), tier=tier))
        return out

    def gen_lr_pick(self) -> list[Spec]:
        """The lr row: DINOv3-LVD x1/3 and x3, clean, seed 1, both datasets = 4 (block A2)."""
        block = str(self.cfg["lr_pick_block"])
        out: list[Spec] = []
        for d in self.core_datasets:
            for mult in (parse_mult(x) for x in self.cfg["lr_mults"]["pick"]):
                out.append(Spec(block, "dinov3_lvd", d, "clean", "clean", 1, self.ov(lr_mult=mult_float(mult)),
                                id_tags=(f"lr{mult_tag(mult)}",), tier=("seed", 1, "clean"), is_pick=True,
                                base_lr_mult=mult))
        return out

    def gen_a3(self) -> list[Spec]:
        """A3 frozen encoder: 3 models x 2 datasets x (clean + worst L2) x 5 seeds = 60."""
        out: list[Spec] = []
        for s in self.seeds:
            for m in self.b["a3_models"]:
                for d in self.core_datasets:
                    out.append(Spec("A3", m, d, "clean", "clean", s, self.ov(frozen_encoder=True),
                                    id_tags=("frozen",), tier=("seed", s, "ablation")))
                    cond, ph = self.worst_condition(d, 1)
                    out.append(Spec("A3", m, d, cond, "L2", s, self.ov(frozen_encoder=True), id_tags=("frozen",),
                                    id_condition="worst", tier=("seed", s, "ablation"), held=ph))
        return out

    def gen_a4(self, block: str = "A4", models: list[str] | None = None,
               tier_fn: Any = None) -> list[Spec]:
        """A4 25% clean subset: 5 models x 2 datasets x 5 seeds = 50 (also S3's Prithvi A4 arm, 10)."""
        out: list[Spec] = []
        for s in self.seeds:
            for m in models or self.core_models:
                for d in self.core_datasets:
                    tier = tier_fn(s) if tier_fn else ("seed", s, "ablation")
                    out.append(Spec(block, m, d, "clean", "clean", s, self.ov(train_subset="clean25"),
                                    id_tags=("sub25",), tier=tier))
        return out

    def gen_a5(self) -> list[Spec]:
        """A5 worst L2 with clean val labels: DINOv3-SAT x 2 datasets x 5 seeds = 10."""
        out: list[Spec] = []
        m = self.b["a5_model"]
        for s in self.seeds:
            for d in self.core_datasets:
                cond, ph = self.worst_condition(d, 1)
                out.append(Spec("A5", m, d, cond, "L2", s, self.ov(val_labels="clean"), id_tags=("valclean",),
                                id_condition="worst", tier=("seed", s, "ablation"), held=ph))
        return out

    def gen_a6(self) -> list[Spec]:
        """A6 ResNet-50 random init = 32 (C29 decomposition):
        lr pick x1/x3 at clean seed 1 on both datasets (4; the picked run doubles as A6 clean s1)
        + clean seeds 2-5 (8) + worst L2 x 5 seeds (10) + second-worst L2 x 5 seeds (10)."""
        m = self.b["a6_model"]
        out: list[Spec] = []
        for d in self.core_datasets:
            for mult in (parse_mult(x) for x in self.cfg["lr_mults"]["a6_pick"]):
                out.append(Spec("A6", m, d, "clean", "clean", 1, self.ov(init="random", lr_mult=mult_float(mult)),
                                id_tags=("rand", f"lr{mult_tag(mult)}"), tier=("seed", 1, "clean"), is_pick=True,
                                base_lr_mult=mult))
        for s in self.seeds:
            for d in self.core_datasets:
                key = f"{m}/{d}"
                if s != 1:
                    out.append(Spec("A6", m, d, "clean", "clean", s, self.ov(init="random"), id_tags=("rand",),
                                    tier=("seed", s, "ablation"), lr_pick_key=key))
                for rank, tag in ((1, "worst"), (2, "worst2")):
                    cond, ph = self.worst_condition(d, rank)
                    out.append(Spec("A6", m, d, cond, "L2", s, self.ov(init="random"), id_tags=("rand",),
                                    id_condition=tag, tier=("seed", s, "ablation"), held=ph, lr_pick_key=key))
        return out

    def gen_a7(self) -> list[Spec]:
        """A7 DOFA-L RGB-only on burn_scars: clean + worst L2 x 5 seeds = 10 (C30). Tail X5."""
        return self._rgb_block("A7", self.b["a7_model"], self.b["a7_dataset"])

    def gen_n4(self) -> list[Spec]:
        """N4 ResNet-50 RGB-only on burn_scars mirrors A7: 10. Tail X5 (cut together with A7)."""
        return self._rgb_block("N4", self.b["n4_model"], self.b["n4_dataset"])

    def _rgb_block(self, block: str, m: str, d: str) -> list[Spec]:
        out: list[Spec] = []
        for s in self.seeds:
            out.append(Spec(block, m, d, "clean", "clean", s, self.ov(bands="rgb"), id_tags=("rgb",),
                            tier=("tail", "X5", s - 1, 0, 1)))
            cond, ph = self.worst_condition(d, 1)
            out.append(Spec(block, m, d, cond, "L2", s, self.ov(bands="rgb"), id_tags=("rgb",),
                            id_condition="worst", tier=("tail", "X5", s - 1, 0, 1), held=ph))
        return out

    def gen_n1(self) -> list[Spec]:
        """N1 (D-8) SAT lr sensitivity: x1/3 and x3, clean, seed 1, both datasets = 4."""
        m = self.b["n1_model"]
        out: list[Spec] = []
        for d in self.core_datasets:
            for mult in (parse_mult(x) for x in self.cfg["lr_mults"]["pick"]):
                out.append(Spec("N1", m, d, "clean", "clean", 1, self.ov(lr_mult=mult_float(mult)),
                                id_tags=(f"lr{mult_tag(mult)}",), tier=("seed", 1, "clean"), base_lr_mult=mult))
        return out

    def gen_n2(self) -> list[Spec]:
        """N2 noisy-lr: {SAT, LVD} x {x1/3, x3} x worst L2 x seeds 1-2 x 2 datasets = 16.
        lr_mult is relative to the GB-2 lr; for LVD it is scaled by the LVD pick at resolve-lr."""
        out: list[Spec] = []
        for s in self.b["n2_seeds"]:
            for m in self.b["n2_models"]:
                for d in self.core_datasets:
                    cond, ph = self.worst_condition(d, 1)
                    for mult in (parse_mult(x) for x in self.cfg["lr_mults"]["n2"]):
                        out.append(Spec("N2", m, d, cond, "L2", int(s), self.ov(lr_mult=mult_float(mult)),
                                        id_tags=(f"lr{mult_tag(mult)}",), id_condition="worst",
                                        tier=("seed", int(s), "ablation"), held=ph, base_lr_mult=mult))
        return out

    def gen_n3(self) -> list[Spec]:
        """N3 fixed-length memorisation control: SAT full + SAT frozen x worst L2 x seeds 1-2 x 2 datasets = 8.
        No early stopping, max_epochs 50. Tail X4."""
        m = self.b["n3_model"]
        out: list[Spec] = []
        for i, s in enumerate(self.b["n3_seeds"]):
            for d in self.core_datasets:
                cond, ph = self.worst_condition(d, 1)
                for frozen in (False, True):
                    tags = ("ep50", "frozen") if frozen else ("ep50",)
                    out.append(Spec("N3", m, d, cond, "L2", int(s),
                                    self.ov(frozen_encoder=frozen, early_stopping=False,
                                            max_epochs=int(self.b["n3_max_epochs"])),
                                    id_tags=tags, id_condition="worst", tier=("tail", "X4", i, 0, 1), held=ph))
        return out

    def gen_n5(self) -> list[Spec]:
        """N5 conditional: DINOv3 pair x (clean + 4 L2 types) x 2 datasets x seeds 6-8 = 60. Held (X0)."""
        out: list[Spec] = []
        for i, s in enumerate(int(x) for x in self.cfg["n5_seeds"]):
            for m in self.b["n5_models"]:
                for d in self.core_datasets:
                    out.append(Spec("N5", m, d, "clean", "clean", s, self.ov(), tier=("tail", "X0", i, 0, 2), held=True))
                    for t in self.types:
                        out.append(Spec("N5", m, d, t, "L2", s, self.ov(), tier=("tail", "X0", i, 1, 2), held=True))
        return out

    def gen_s1(self) -> list[Spec]:
        """S1 Sen1Floods11 real noise: 5 models x {hand, otsu} x 5 seeds = 50. Tail X3."""
        d = self.b["s1_dataset"]
        otsu_level = str(self.b["s1_otsu_level"])
        out: list[Spec] = []
        for s in self.seeds:
            for m in self.b["s1_models"]:
                out.append(Spec("S1", m, d, "clean", "clean", s, self.ov(), tier=("tail", "X3", s - 1, 0, 1)))
                out.append(Spec("S1", m, d, "otsu", otsu_level, s, self.ov(), tier=("tail", "X3", s - 1, 0, 1)))
        return out

    def gen_s2(self) -> list[Spec]:
        """S2 class-weighted loss: {SAT, R50} on FLAIR-2, clean + omission L2, 5 seeds = 20. Tail X2."""
        d = self.b["s2_dataset"]
        t = self.b["s2_noise_type"]
        out: list[Spec] = []
        for s in self.seeds:
            for m in self.b["s2_models"]:
                out.append(Spec("S2", m, d, "clean", "clean", s, self.ov(class_weighted=True), id_tags=("cw",),
                                tier=("tail", "X2", s - 1, 0, 1)))
                out.append(Spec("S2", m, d, t, "L2", s, self.ov(class_weighted=True), id_tags=("cw",),
                                tier=("tail", "X2", s - 1, 0, 1)))
        return out

    def gen_s3(self) -> list[Spec]:
        """S3 Prithvi-EO-2 300M-TL: 9 conditions x 2 datasets x 5 seeds (90) + A4 arm (10) = 100. Tail X1."""
        m = self.b["s3_model"]
        out: list[Spec] = []
        for s in self.seeds:
            for d in self.core_datasets:
                out.append(Spec("S3", m, d, "clean", "clean", s, self.ov(), tier=("tail", "X1", s - 1, 0, 4)))
                for lvl_idx, lvl in enumerate(self.levels):
                    for t in self.types:
                        out.append(Spec("S3", m, d, t, lvl, s, self.ov(), tier=("tail", "X1", s - 1, 1 + lvl_idx, 4)))
        out.extend(self.gen_a4("S3", [m], tier_fn=lambda s: ("tail", "X1", s - 1, 3, 4)))
        return out

    def gen_s4(self) -> list[Spec]:
        """S4 ResNet-50 SSL4EO-S12 MoCo: 9 conditions x 2 datasets x 5 seeds (90) + A4 arm (10)
        = 100. Same layout as S3; tail X00, queued after S3 (and after the held N5), i.e. cut first."""
        m = self.b["s4_model"]
        out: list[Spec] = []
        for s in self.seeds:
            for d in self.core_datasets:
                out.append(Spec("S4", m, d, "clean", "clean", s, self.ov(), tier=("tail", "X00", s - 1, 0, 4)))
                for lvl_idx, lvl in enumerate(self.levels):
                    for t in self.types:
                        out.append(Spec("S4", m, d, t, lvl, s, self.ov(), tier=("tail", "X00", s - 1, 1 + lvl_idx, 4)))
        out.extend(self.gen_a4("S4", [m], tier_fn=lambda s: ("tail", "X00", s - 1, 3, 4)))
        return out

    def _s4_layout(self, block: str, m: str, tail: str, n_subs: int = 4, sub0: int = 0, skip_clean_s1: bool = False,
                   **ov: Any) -> list[Spec]:
        """S3/S4 layout for one model: 9 conditions x 2 datasets x 5 seeds (90) + A4 25% clean arm (10).
        ``skip_clean_s1``: the clean seed-1 cell is an lr-pick arm of another block (S5: the picked S5lr arm)."""
        out: list[Spec] = []
        for s in self.seeds:
            for d in self.core_datasets:
                if not (skip_clean_s1 and s == self.seeds[0]):
                    out.append(Spec(block, m, d, "clean", "clean", s, self.ov(**ov), tier=("tail", tail, s - 1, sub0, n_subs)))
                for lvl_idx, lvl in enumerate(self.levels):
                    for t in self.types:
                        out.append(Spec(block, m, d, t, lvl, s, self.ov(**ov),
                                        tier=("tail", tail, s - 1, sub0 + 1 + lvl_idx, n_subs)))
        for s in self.seeds:
            for d in self.core_datasets:
                out.append(Spec(block, m, d, "clean", "clean", s, self.ov(train_subset="clean25", **ov),
                                id_tags=("sub25",), tier=("tail", tail, s - 1, sub0 + 3, n_subs)))
        return out

    def gen_s5(self) -> list[Spec]:
        """S5 random-init ViT-L, tail X000 (queued after S4; cut second, after S6):
        S5lr = lr pick x1/x3/x10 (lr_mults.s5_pick, relative to dinov3_sat's C4 lr), clean seed 1, 2 datasets = 6,
        at the head of the tail; then the S4 layout with init random, whose clean seed-1 cell IS the picked S5lr
        arm (as A6, C29: a separate S5 clean-s1 job would have the run_id of the x1 arm before the pick and of
        the picked arm after it, i.e. always a duplicate run): 88 + 10 = 98 S5 jobs, 90 main-grid cells.
        Every S5 job depends_on its dataset's S5lr arms (_attach_dependencies) and takes the pick via
        resolve-lr (lr_pick_key)."""
        m = self.b["s5_model"]
        out: list[Spec] = []
        for d in self.core_datasets:
            for mult in (parse_mult(x) for x in self.cfg["lr_mults"]["s5_pick"]):
                out.append(Spec("S5lr", m, d, "clean", "clean", 1, self.ov(init="random", lr_mult=mult_float(mult)),
                                id_tags=(f"lr{mult_tag(mult)}",), tier=("tail", "X000", 0, 0, 5), is_pick=True,
                                base_lr_mult=mult))
        out.extend(self._s4_layout("S5", m, "X000", n_subs=5, sub0=1, skip_clean_s1=True, init="random"))
        return out

    def gen_s6(self) -> list[Spec]:
        """S6 DINOv3 ConvNeXt-L LVD-1689M: S4 layout (90 + 10) = 100, tail X0000 (queued last, cut first)."""
        return self._s4_layout("S6", self.b["s6_model"], "X0000")

    def gen_n6(self) -> list[Spec]:
        """N6 matched-lr SAT (core, never cut): dinov3_sat at lr_mult x1/3 (lr_mults.n6, the LVD pick),
        clean + the four L2 types x 2 datasets x 5 seeds = 50 cells. Explicit conditions (no WORST placeholder) and
        a fixed lr_mult (no lr_pick_key, no depends_on): resolve-worst / resolve-lr never rewrite these jobs.
        Queue tail N6 (6500-6999): after the A1 work (X6 ends 6499), before A7/N4 (X5), N3, S1-S6 and N5.
        Cells that already are N1/N2 runs (same run_id) are dropped in build (Grid.n6_aliases)."""
        m = self.b["n6_model"]
        mult = parse_mult(self.cfg["lr_mults"]["n6"])
        tag = (f"lr{mult_tag(mult)}",)
        out: list[Spec] = []
        for s in self.seeds:
            for d in self.core_datasets:
                out.append(Spec("N6", m, d, "clean", "clean", s, self.ov(lr_mult=mult_float(mult)), id_tags=tag,
                                tier=("tail", "N6", s - 1, 0, 1), base_lr_mult=mult))
                for t in self.types:
                    out.append(Spec("N6", m, d, t, "L2", s, self.ov(lr_mult=mult_float(mult)), id_tags=tag,
                                    tier=("tail", "N6", s - 1, 0, 1), base_lr_mult=mult))
        return out

    def gen_n7(self) -> list[Spec]:
        """N7 second-decoder re-grid (core, never cut): every core model with
        ``overrides.decoder = blocks.n7_decoder`` (the SegFormer all-MLP head), GB-2 recipe otherwise.
        (a) A1 re-grid: 5 models x 2 datasets x (clean + 4 types x L1 + 4 types x L2) x 5 seeds = 450, LVD at its
        A1 rate (blocks.n7_regrid_lr, the fixed x1/3 pick, as N6: never re-resolved), job tag ``segf``.
        (b) matched-rate arm of the DINOv3 pair: blocks.n7_matched (SAT x1/3, LVD x1) x 2 datasets x (clean + 4 L2
        types) x 5 seeds = 100, tags ``segf-lr0.33`` / ``segf-lr1``.  550 cells, no alias possible (the decoder
        override enters every run_id). Queue tail N7 (index order: seed, model, dataset, condition; (a) then (b))."""
        return self.gen_decoder_block("N7")

    def gen_n9(self) -> list[Spec]:
        """N9 (the Mask2Former head; core, never cut): the N7 layout with
        ``overrides.decoder = blocks.n9_decoder`` (mask2former_lite), tag ``m2f``, 550 cells, queue tail N9 after N7."""
        return self.gen_decoder_block("N9")

    def gen_n10(self) -> list[Spec]:
        """N10 (the SAM head; core, never cut): the N7 layout with
        ``overrides.decoder = blocks.n10_decoder`` (sam_lite), tag ``sam``, 550 cells, queue tail N10 after N9."""
        return self.gen_decoder_block("N10")

    def gen_decoder_block(self, block: str) -> list[Spec]:
        """The N7 layout for ``block`` in DECODER_BLOCKS: n7_models x 2 datasets x 9 conditions x 5 seeds (450, LVD at
        n7_regrid_lr) plus the n7_matched arm at clean + 4 L2 types (100); every job carries the block's decoder
        override and tag. Same cells, ids (tag apart), order and priorities within the block's tail as N7."""
        b = self.b
        dec_key, tag = DECODER_BLOCKS[block]
        dec = str(b[dec_key])
        regrid_lr = {m: parse_mult(x) for m, x in (b.get("n7_regrid_lr") or {}).items()}
        out: list[Spec] = []
        idx = 0
        for s in self.seeds:
            for m in b["n7_models"]:
                for d in self.core_datasets:
                    mult = regrid_lr.get(m, Fraction(1))
                    ov = dict(decoder=dec, lr_mult=mult_float(mult))
                    out.append(Spec(block, m, d, "clean", "clean", s, self.ov(**ov), id_tags=(tag,),
                                    tier=("index", block, idx), base_lr_mult=mult))
                    idx += 1
                    for lvl in ("L2", "L1"):
                        for t in self.types:
                            out.append(Spec(block, m, d, t, lvl, s, self.ov(**ov), id_tags=(tag,),
                                            tier=("index", block, idx), base_lr_mult=mult))
                            idx += 1
        for s in self.seeds:
            for m, x in (b.get("n7_matched") or {}).items():
                mult = parse_mult(x)
                tags = (tag, f"lr{mult_tag(mult)}")
                for d in self.core_datasets:
                    out.append(Spec(block, m, d, "clean", "clean", s, self.ov(decoder=dec, lr_mult=mult_float(mult)),
                                    id_tags=tags, tier=("index", block, idx), base_lr_mult=mult))
                    idx += 1
                    for t in self.types:
                        out.append(Spec(block, m, d, t, "L2", s, self.ov(decoder=dec, lr_mult=mult_float(mult)),
                                        id_tags=tags, tier=("index", block, idx), base_lr_mult=mult))
                        idx += 1
        return out

    def gen_n8(self) -> list[Spec]:
        """N8 matched learning rate for every core model (core, never cut): the N6
        pattern for the four models that have one rate only: blocks.n8_rates (LVD x1, DOFA-L / TerraMind-L / ResNet-50
        x1/3), clean + the four L2 types, 2 datasets, 5 seeds = 200 cells, UNet decoder, GB-2 recipe otherwise.
        Fixed multipliers (as N6), explicit conditions, no depends_on. Cells that already are runs of another block
        (LVD x1 clean s1 = the A1 x1 pick arm, LVD x1 at the worst L2 type s1-2 = N2 x3 after resolve-lr 1/3) are
        dropped in build (Grid.n8_aliases): 198 jobs unresolved, 194 with the live resolutions.
        Queue tail N8 (index order: seed, model, dataset, condition), before N7."""
        out: list[Spec] = []
        idx = 0
        for s in self.seeds:
            for m, x in (self.b.get("n8_rates") or {}).items():
                mult = parse_mult(x)
                tag = (f"lr{mult_tag(mult)}",)
                for d in self.core_datasets:
                    out.append(Spec("N8", m, d, "clean", "clean", s, self.ov(lr_mult=mult_float(mult)), id_tags=tag,
                                    tier=("index", "N8", idx), base_lr_mult=mult))
                    idx += 1
                    for t in self.types:
                        out.append(Spec("N8", m, d, t, "L2", s, self.ov(lr_mult=mult_float(mult)), id_tags=tag,
                                        tier=("index", "N8", idx), base_lr_mult=mult))
                        idx += 1
        return out

    def gen_n11(self) -> list[Spec]:
        """N11: the N7 layout with the full Mask2Former head (Hungarian matching set loss, deep
        supervision; ``overrides.decoder = blocks.n11_decoder``, impl mask2former_full), tag ``m2ff``: 550 cells."""
        return self.gen_decoder_block("N11")

    def gen_n15(self) -> list[Spec]:
        """N15: the N7 layout with SAM's own mask decoder initialised
        from the SAM ViT-B weights (overrides.decoder = blocks.n15_decoder = sam_pretrained), tag ``samp``: 550 cells.
        N10 (sam_lite, the same architecture from scratch) is its control."""
        return self.gen_decoder_block("N15")

    def gen_n12(self) -> list[Spec]:
        """N12: the realistic level LR on the two current datasets. (a) n12_models x 2 datasets x 4 types
        x LR x 5 seeds = 200, LVD at its fixed A1 rate (n12_regrid_lr); (b) the matched-rate arm of the DINOv3 pair at LR,
        n12_matched x 2 datasets x 4 types x 5 seeds = 80. 280 cells, UNet decoder, GB-2 recipe otherwise. The clean
        baselines are the A1 clean runs (and the N6 / A1 x1 arms for (b)), so N12 adds no clean cell. Tail N12."""
        b = self.b
        level = str(b.get("n12_level", "LR"))
        regrid_lr = {m: parse_mult(x) for m, x in (b.get("n12_regrid_lr") or {}).items()}
        out: list[Spec] = []
        idx = 0
        for s in self.seeds:
            for m in b["n12_models"]:
                for d in self.core_datasets:
                    mult = regrid_lr.get(m, Fraction(1))
                    for t in self.types:
                        out.append(Spec("N12", m, d, t, level, s, self.ov(lr_mult=mult_float(mult)),
                                        tier=("index", "N12", idx), base_lr_mult=mult))
                        idx += 1
        for s in self.seeds:
            for m, x in (b.get("n12_matched") or {}).items():
                mult = parse_mult(x)
                tags = (f"lr{mult_tag(mult)}",)
                for d in self.core_datasets:
                    for t in self.types:
                        out.append(Spec("N12", m, d, t, level, s, self.ov(lr_mult=mult_float(mult)), id_tags=tags,
                                        tier=("index", "N12", idx), base_lr_mult=mult))
                        idx += 1
        return out

    def gen_n13(self) -> list[Spec]:
        """N13: the F2 seed extension. n13_models (DOFA-L, TerraMind-L, ResNet-50) on
        n13_dataset (HLS Burn Scars) x (clean + 4 types at L2) x n13_seeds (6-8) = 45 cells, A1 settings otherwise
        (UNet decoder, GB-2 rate), so with N5 (the DINOv3 pair at seeds 6-8) every core model has 8 seeds on the
        contrast whose minimum detectable effect was 8.1 points at 5 seeds. Index tail N13."""
        b = self.b
        out: list[Spec] = []
        idx = 0
        for s in (int(x) for x in b["n13_seeds"]):
            for m in b["n13_models"]:
                d = b["n13_dataset"]
                out.append(Spec("N13", m, d, "clean", "clean", s, self.ov(), tier=("index", "N13", idx)))
                idx += 1
                for t in self.types:
                    out.append(Spec("N13", m, d, t, "L2", s, self.ov(), tier=("index", "N13", idx)))
                    idx += 1
        return out

    def gen_n14(self) -> list[Spec]:
        """N14: two standard noisy-label
        mitigation losses (n14_losses: generalized cross-entropy, soft bootstrapping; geocv.losses) on the A1 setting,
        n14_models x 2 datasets x (clean + 4 types at L2) x 5 seeds per loss = 250 each, 500 in all, LVD at its fixed
        A1 rate (n14_regrid_lr). Each loss carries its own clean baseline, so its drop is read against CE's drop of
        the same cell (the A1 runs). Index tail N14, job tag = the loss tag."""
        b = self.b
        regrid_lr = {m: parse_mult(x) for m, x in (b.get("n14_regrid_lr") or {}).items()}
        out: list[Spec] = []
        idx = 0
        for loss, tag in (b.get("n14_losses") or {}).items():
            for s in self.seeds:
                for m in b["n14_models"]:
                    mult = regrid_lr.get(m, Fraction(1))
                    for d in self.core_datasets:
                        ov = self.ov(loss=str(loss), lr_mult=mult_float(mult))
                        out.append(Spec("N14", m, d, "clean", "clean", s, ov, id_tags=(str(tag),),
                                        tier=("index", "N14", idx), base_lr_mult=mult))
                        idx += 1
                        for t in self.types:
                            out.append(Spec("N14", m, d, t, "L2", s, ov, id_tags=(str(tag),),
                                            tier=("index", "N14", idx), base_lr_mult=mult))
                            idx += 1
        return out

    def gen_d(self, block: str) -> list[Spec]:
        """D1..D7: one extension dataset
        (blocks.d_blocks[block]) in four sub-blocks, enumerated in this order (index tail = the block's queue order):
        core   d_models x (clean + 4 types x {L2, L1}) x 5 seeds = 225, LVD at the fixed d_regrid_lr rate (as N7)
        real   d_models x the real-pair condition (d_real, level d_real_level, noise_seed 0, tag ``real``) x 5 seeds = 25
        mlr    d_matched (SAT x1/3, LVD x1) x (clean + 4 L2 types) x 5 seeds = 50, tags ``lr<mult>``
        dec    d_decoders x d_decoder_models x (clean + 4 L2 types) x 5 seeds = 150, tag = the decoder tag
        450 cells with a real pair, 425 without. No aliases (a fresh dataset shares no run with any earlier block)."""
        b = self.b
        d = str(b["d_blocks"][block])
        real = (b.get("d_real") or {}).get(d)
        real_level = str(b.get("d_real_level", "REAL"))
        regrid_lr = {m: parse_mult(x) for m, x in (b.get("d_regrid_lr") or {}).items()}
        out: list[Spec] = []
        idx = 0
        for s in self.seeds:
            for m in b["d_models"]:
                mult = regrid_lr.get(m, Fraction(1))
                ov = dict(lr_mult=mult_float(mult))
                out.append(Spec(block, m, d, "clean", "clean", s, self.ov(**ov), tier=("index", block, idx), base_lr_mult=mult))
                idx += 1
                for lvl in ("L2", "L1"):
                    for t in self.types:
                        out.append(Spec(block, m, d, t, lvl, s, self.ov(**ov), tier=("index", block, idx), base_lr_mult=mult))
                        idx += 1
        realcov = d in set(b.get("d_realcov") or [])   # the real pair covers part of the subset only
        if real:
            for s in self.seeds:
                for m in b["d_models"]:
                    mult = regrid_lr.get(m, Fraction(1))
                    rov = dict(lr_mult=mult_float(mult), **({"train_subset": "realcov"} if realcov else {}))
                    out.append(Spec(block, m, d, str(real), real_level, s, self.ov(**rov), id_tags=("real",),
                                    tier=("index", block, idx), base_lr_mult=mult, noise_seed=0))
                    idx += 1
        for s in self.seeds:
            for m, x in (b.get("d_matched") or {}).items():
                mult = parse_mult(x)
                tags = (f"lr{mult_tag(mult)}",)
                out.append(Spec(block, m, d, "clean", "clean", s, self.ov(lr_mult=mult_float(mult)), id_tags=tags,
                                tier=("index", block, idx), base_lr_mult=mult))
                idx += 1
                for t in self.types:
                    out.append(Spec(block, m, d, t, "L2", s, self.ov(lr_mult=mult_float(mult)), id_tags=tags,
                                    tier=("index", block, idx), base_lr_mult=mult))
                    idx += 1
        for s in self.seeds:
            for dec, tag in (b.get("d_decoders") or {}).items():
                for m in b.get("d_decoder_models") or []:
                    mult = regrid_lr.get(m, Fraction(1))
                    ov = dict(decoder=str(dec), lr_mult=mult_float(mult))
                    out.append(Spec(block, m, d, "clean", "clean", s, self.ov(**ov), id_tags=(str(tag),),
                                    tier=("index", block, idx), base_lr_mult=mult))
                    idx += 1
                    for t in self.types:
                        out.append(Spec(block, m, d, t, "L2", s, self.ov(**ov), id_tags=(str(tag),),
                                        tier=("index", block, idx), base_lr_mult=mult))
                        idx += 1
        if real and realcov:
            # the clean baseline of the coverage-restricted real arm (same tiles, same rates), appended last so every
            # earlier D job keeps its index; tag realcov
            for s in self.seeds:
                for m in b["d_models"]:
                    mult = regrid_lr.get(m, Fraction(1))
                    out.append(Spec(block, m, d, "clean", "clean", s,
                                    self.ov(lr_mult=mult_float(mult), train_subset="realcov"), id_tags=("realcov",),
                                    tier=("index", block, idx), base_lr_mult=mult))
                    idx += 1
        return out

    # ---- assembly

    def specs(self) -> list[Spec]:
        specs = (self.gen_a1() + self.gen_lr_pick() + self.gen_a3() + self.gen_a4() + self.gen_a5()
                 + self.gen_a6() + self.gen_a7() + self.gen_n1() + self.gen_n2() + self.gen_n3()
                 + self.gen_n4() + self.gen_n5() + self.gen_s1() + self.gen_s2() + self.gen_s3() + self.gen_s4()
                 + self.gen_s5() + self.gen_s6() + self.gen_n6() + self.gen_n7() + self.gen_n8() + self.gen_n9()
                 + self.gen_n10() + self.gen_n11() + self.gen_n12() + self.gen_n13() + self.gen_n14() + self.gen_n15())
        for blk in EXTENSION_BLOCKS:
            if blk in (self.b.get("d_blocks") or {}):
                specs += self.gen_d(blk)
        held_blocks = set(self.cfg.get("held_blocks", []))
        for sp in specs:
            if sp.block in held_blocks:
                sp.held = True
            if sp.noise_seed is None:
                sp.noise_seed = sp.seed
        self._attach_dependencies(specs)
        self._apply_lr_picks(specs)
        return specs

    def _attach_dependencies(self, specs: list[Spec]) -> None:
        """LVD main-grid/N2/A4/N5 jobs wait for the LVD lr pick; A6 dependents wait for the A6 lr pick;
        S5 jobs wait for the S5lr pick (and take it via lr_pick_key)."""
        pick_block = str(self.cfg["lr_pick_block"])
        lvd_pick: dict[str, list[str]] = defaultdict(list)
        a6_pick: dict[str, list[str]] = defaultdict(list)
        s5_pick: dict[str, list[str]] = defaultdict(list)
        for sp in specs:
            if sp.is_pick and sp.block == pick_block:
                lvd_pick[sp.dataset].append(self.job_id(sp))
            elif sp.is_pick and sp.block == "A6":
                a6_pick[sp.dataset].append(self.job_id(sp))
            elif sp.is_pick and sp.block == "S5lr":
                s5_pick[sp.dataset].append(self.job_id(sp))
            if sp.block == "A1" and sp.model == "dinov3_lvd" and sp.condition == "clean" and sp.seed == 1:
                lvd_pick[sp.dataset].append(self.job_id(sp))   # the x1 arm of the pick
                sp.is_pick = True
        for sp in specs:
            if sp.is_pick or sp.block in FIXED_LR_BLOCKS:   # N7-N10 carry fixed multipliers (as N6): no pick, no deps
                continue
            if sp.model == "dinov3_lvd" and sp.dataset in lvd_pick:
                sp.depends_on = sorted(lvd_pick[sp.dataset])
                sp.lr_pick_key = f"dinov3_lvd/{sp.dataset}"
            elif sp.block == "A6" and sp.dataset in a6_pick:
                sp.depends_on = sorted(a6_pick[sp.dataset])
            elif sp.block == "S5" and sp.dataset in s5_pick:
                sp.depends_on = sorted(s5_pick[sp.dataset])
                sp.lr_pick_key = f"{sp.model}/{sp.dataset}"

    def _apply_lr_picks(self, specs: list[Spec]) -> None:
        for sp in specs:
            if sp.lr_pick_key is None:
                continue
            model, dataset = sp.lr_pick_key.split("/")
            pick = self.res.lr_pick(model, dataset)
            if pick is None:
                continue
            sp.overrides["lr_mult"] = mult_float(sp.base_lr_mult * pick)
            # The x1 arm becomes the picked arm, so it is rewritten too (may collide; see build).
        # The kept LVD clean-s1 checkpoint (and its qualitative tiles) must come from the arm that
        # is part of the reported grid: the pick-arm whose multiplier equals the LVD pick, not
        # unconditionally the A1 x1 arm.
        pick_block = str(self.cfg["lr_pick_block"])
        for sp in specs:
            if sp.model != "dinov3_lvd" or sp.condition != "clean" or sp.seed != 1 or not sp.is_pick:
                continue
            if sp.block not in ("A1", pick_block):
                continue
            pick = self.res.lr_pick("dinov3_lvd", sp.dataset)
            if pick is None:
                sp.overrides["keep_checkpoint"] = sp.block == "A1"
            else:
                sp.overrides["keep_checkpoint"] = sp.base_lr_mult == pick

    def build(self) -> list[dict[str, Any]]:
        """Full job list in protocol key order, sorted by (priority, seed, job_id)."""
        jobs: list[dict[str, Any]] = []
        keep = set(self.res.blocks) if self.res.blocks is not None else None
        # Every block is built before the --block filter is applied, so a block file sees the same run_id
        # collisions (N6 aliases) as the full grid.
        for sp in self.specs():
            lane = self.lane_of(sp.model)
            est = self.est_minutes(sp, lane)
            job: dict[str, Any] = {
                "job_id": self.job_id(sp), "run_id": "", "block": sp.block, "model": sp.model,
                "dataset": sp.dataset, "condition": sp.condition, "level": sp.level, "seed": sp.seed,
                "noise_seed": int(sp.noise_seed if sp.noise_seed is not None else sp.seed),
                "overrides": dict(sp.overrides), "lane": lane, "priority": self.priority(sp, est),
                "depends_on": list(sp.depends_on), "est_minutes": est,
                "status": "held" if sp.held else "queued",
                "mask_sha": None, "subset_sha": None,
            }
            mask_sha, subset_sha = self.artefact_shas(job)
            job["run_id"] = self.run_id(job, mask_sha, subset_sha)
            # Shipped with the job so the agent can GET /artifacts/masks/<mask_sha>.npz and the
            # harness can verify the artefacts it trains on (null until bind-masks).
            job["mask_sha"], job["subset_sha"] = mask_sha, subset_sha
            job["_is_pick"] = sp.is_pick
            jobs.append(job)
        jobs = self._drop_aliases(jobs)
        self._resolve_collisions(jobs)
        for job in jobs:
            job.pop("_is_pick", None)
        if keep is not None:
            jobs = [j for j in jobs if j["block"] in keep]
        ids = Counter(j["job_id"] for j in jobs)
        dups = [k for k, v in ids.items() if v > 1]
        if dups:
            raise RuntimeError(f"duplicate job_id: {dups[:5]}")
        jobs.sort(key=lambda j: (j["priority"], j["seed"], j["job_id"]))
        return jobs

    def _drop_aliases(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Cells of an ALIAS_BLOCKS block whose run_id already belongs to a job of another block are the same run
        (N6: SAT x1/3 clean s1 = N1, SAT x1/3 at the worst L2 type seeds 1-2 = N2 after resolve-worst; N8: LVD x1
        clean s1 = the A1 x1 pick arm, LVD x1 at the worst L2 type seeds 1-2 = N2 x3 after resolve-lr 1/3): no second
        job, the analysis takes the existing run. Recorded in self.aliases[block] (job_id -> existing job_id)."""
        other = {j["run_id"]: j["job_id"] for j in jobs if j["block"] not in ALIAS_BLOCKS}
        drop: set[str] = set()
        for b in ALIAS_BLOCKS:
            self.aliases[b] = {j["job_id"]: other[j["run_id"]] for j in jobs if j["block"] == b and j["run_id"] in other}
            drop |= set(self.aliases[b])
        return [j for j in jobs if j["job_id"] not in drop]

    @staticmethod
    def _resolve_collisions(jobs: list[dict[str, Any]]) -> None:
        """After an lr pick != x1 the A1 clean-s1 cell equals an lr-pick run: cancel the duplicate."""
        by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for j in jobs:
            by_run[j["run_id"]].append(j)
        for group in by_run.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda j: (not j["_is_pick"], j["priority"], j["job_id"]))
            winner = group[0]
            if not winner["_is_pick"]:
                raise RuntimeError("unexpected run_id collision without an lr-pick arm: "
                                   + ", ".join(j["job_id"] for j in group))
            for loser in group[1:]:
                loser["status"] = "cancelled"


# --------------------------------------------------------------------------- validation


def validate_job(job: dict[str, Any], cfg: dict[str, Any], job_ids: set[str] | None = None) -> list[str]:
    """Return a list of schema violations (empty = valid)."""
    errs: list[str] = []
    if tuple(job.keys()) != JOB_KEYS:
        errs.append(f"keys {tuple(job.keys())} != {JOB_KEYS}")
        return errs
    if not isinstance(job["job_id"], str) or not JOB_ID_RE.match(job["job_id"]):
        errs.append(f"bad job_id {job['job_id']!r}")
    if not isinstance(job["run_id"], str) or not SHA1_RE.match(job["run_id"]):
        errs.append("run_id is not a sha1 hex")
    if job["block"] not in ALL_BLOCKS:
        errs.append(f"bad block {job['block']}")
    models = set(cfg["models"]["core"]) | set(cfg["models"]["stretch"])
    datasets = set(cfg["datasets"]["core"]) | set(cfg["datasets"]["stretch"]) | set(cfg["datasets"].get("extension") or [])
    if job["model"] not in models:
        errs.append(f"bad model {job['model']}")
    if job["dataset"] not in datasets:
        errs.append(f"bad dataset {job['dataset']}")
    placeholders = set(cfg["placeholders"].values())
    real_conds = set((cfg["blocks"].get("d_real") or {}).values())   # real-pair mask conditions (level REAL)
    real_level = str(cfg["blocks"].get("d_real_level", "REAL"))
    conditions = {"clean", "otsu"} | set(cfg["noise_types"]) | real_conds
    cond, level = job["condition"], job["level"]
    if cond in placeholders:
        if job["status"] != "held":
            errs.append(f"placeholder condition {cond} must be held, got {job['status']}")
    elif cond not in conditions:
        errs.append(f"bad condition {cond}")
    if level not in LEVELS:
        errs.append(f"bad level {level}")
    if (cond == "clean") != (level == "clean"):
        errs.append(f"condition {cond} / level {level} mismatch")
    if (level == real_level) != (cond in real_conds):
        errs.append(f"level {real_level} is for (and only for) a real-pair condition, got {cond} / {level}")
    if cond in real_conds and job["dataset"] not in [d for d, c in (cfg["blocks"].get("d_real") or {}).items() if c == cond]:
        errs.append(f"real condition {cond} is not defined for dataset {job['dataset']}")
    for key in ("seed", "noise_seed", "priority", "est_minutes"):
        if not isinstance(job[key], int) or isinstance(job[key], bool):
            errs.append(f"{key} must be int")
    if isinstance(job["seed"], int) and job["seed"] < 1:
        errs.append("seed < 1")
    if isinstance(job["est_minutes"], int) and job["est_minutes"] < 1:
        errs.append("est_minutes < 1")
    if isinstance(job["priority"], int) and job["priority"] < 0:
        errs.append("priority < 0")
    ov = job["overrides"]
    # "decoder" (N7 / N9 / N10) is optional: absent means the model YAML's decoder, so pre-N7 job dicts stay valid
    optional = {"decoder", "loss"}   # "loss" (N14) likewise
    if not isinstance(ov, dict) or (set(ov) - optional) != (set(cfg["overrides_default"]) - optional):
        errs.append("overrides keys differ from overrides_default")
    else:
        if not isinstance(ov["frozen_encoder"], bool) or not isinstance(ov["class_weighted"], bool) \
                or not isinstance(ov["early_stopping"], bool) or not isinstance(ov["keep_checkpoint"], bool):
            errs.append("boolean override has a non-bool value")
        if ov["train_subset"] not in (None, "clean25", "realcov"):
            errs.append(f"bad train_subset {ov['train_subset']}")
        if ov["val_labels"] not in ("noisy", "clean"):
            errs.append(f"bad val_labels {ov['val_labels']}")
        if ov["bands"] not in (None, "rgb"):
            errs.append(f"bad bands {ov['bands']}")
        if ov["init"] not in ("pretrained", "random"):
            errs.append(f"bad init {ov['init']}")
        if not isinstance(ov["lr_mult"], (int, float)) or ov["lr_mult"] <= 0:
            errs.append("lr_mult must be a positive number")
        if not isinstance(ov["max_epochs"], int) or ov["max_epochs"] < 1:
            errs.append("max_epochs must be a positive int")
        if ov.get("loss") not in (None, "gce", "bootstrap"):
            errs.append(f"bad loss {ov.get('loss')}")
    if job["lane"] not in cfg["lanes"]["minutes"]:
        errs.append(f"unknown lane {job['lane']}")
    elif job["model"] in ((cfg["lanes"].get("exclude_models") or {}).get(job["lane"]) or []):   # memory rule
        errs.append(f"model {job['model']} is excluded from lane {job['lane']} (lanes.exclude_models)")
    if not isinstance(job["depends_on"], list) or not all(isinstance(x, str) for x in job["depends_on"]):
        errs.append("depends_on must be a list of job_ids")
    elif job_ids is not None:
        unknown = [x for x in job["depends_on"] if x not in job_ids]
        if unknown:
            errs.append(f"depends_on refers to unknown jobs {unknown}")
        if job["job_id"] in job["depends_on"]:
            errs.append("job depends on itself")
    if job["status"] not in STATUSES:
        errs.append(f"bad status {job['status']}")
    for key in ("mask_sha", "subset_sha"):
        if job[key] is not None and not (isinstance(job[key], str) and SHA256_RE.match(job[key])):
            errs.append(f"{key} must be null or a sha256 hex")
    if job["mask_sha"] is not None and (cond in ("clean", "otsu") or cond in placeholders):
        errs.append(f"condition {cond} takes no mask_sha")
    return errs


def validate_jobs(jobs: list[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    ids = [j["job_id"] for j in jobs]
    id_set = set(ids)
    errs: list[str] = []
    if len(id_set) != len(ids):
        errs.append("duplicate job_id: " + ", ".join(k for k, v in Counter(ids).items() if v > 1))
    runs = Counter(j["run_id"] for j in jobs if j["status"] != "cancelled")
    dups = [k for k, v in runs.items() if v > 1]
    if dups:
        errs.append(f"duplicate run_id among non-cancelled jobs: {dups[:5]}")
    for j in jobs:
        for e in validate_job(j, cfg, id_set):
            errs.append(f"{j.get('job_id')}: {e}")
    return errs


# --------------------------------------------------------------------------- summary


def block_counts(jobs: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(j["block"] for j in jobs).items()))


def alias_counts(cfg: dict[str, Any], res: Resolutions | None = None) -> dict[str, int]:
    """block -> how many of its cells are existing runs of other blocks under these resolutions
    (N6: 2 before resolve-worst, 6 after; N8: 2 before resolve-worst + resolve-lr 1/3, 6 after)."""
    blocks = [b for b in ALIAS_BLOCKS if b in cfg.get("expected_counts", {})]
    if not blocks:
        return {}
    probe = Resolutions.from_json({**(res or Resolutions()).to_json(), "blocks": None})
    fill_missing_config_hashes(probe, cfg)   # a per-pair table written before the extension datasets lacks their pairs
    g = Grid(cfg, probe)
    g.build()
    return {b: len(g.aliases[b]) for b in blocks}


def n6_alias_count(cfg: dict[str, Any], res: Resolutions | None = None) -> int:
    """How many N6 cells are existing N1/N2 runs under these resolutions (2 before resolve-worst, 6 after)."""
    return alias_counts(cfg, res).get("N6", 0)


def expected_counts(cfg: dict[str, Any], res: Resolutions | None = None) -> tuple[dict[str, int], dict[str, int]]:
    """grid.yaml expected_counts / expected_totals in JOBS: N6 and N8 are listed in
    cells, minus their aliases."""
    counts = dict(cfg["expected_counts"])
    totals = dict(cfg["expected_totals"])
    for b, k in alias_counts(cfg, res).items():
        counts[b] -= k
        totals["core"] -= k
    return counts, totals


def check_counts(jobs: list[dict[str, Any]], cfg: dict[str, Any], blocks: Iterable[str] | None = None,
                 res: Resolutions | None = None) -> list[str]:
    """Compare block counts and totals with grid.yaml; return mismatches.

    With ``blocks`` (a block-filtered jobs file such as grid_s4.jsonl) only those blocks' counts are
    checked, plus that no other block is present; the plan totals are skipped. ``res`` = the resolutions
    the jobs were built with (decides how many N6 cells are N1/N2 runs; default: unresolved).
    """
    counts = block_counts(jobs)
    errs: list[str] = []
    exp_counts, exp_totals = expected_counts(cfg, res)
    if blocks is not None:
        want = set(blocks)
        for block in sorted(want):
            n = exp_counts.get(block)
            if n is None or counts.get(block, 0) != n:
                errs.append(f"{block}: {counts.get(block, 0)} != {n}")
        extra = sorted(set(counts) - want)
        if extra:
            errs.append(f"blocks outside the filter {sorted(want)}: {extra}")
        return errs
    for block, n in exp_counts.items():
        if counts.get(block, 0) != n:
            errs.append(f"{block}: {counts.get(block, 0)} != {n}")
    totals = {
        "core": sum(counts.get(b, 0) for b in CORE_BLOCKS),
        "stretch": sum(counts.get(b, 0) for b in STRETCH_BLOCKS),
        "conditional": sum(counts.get(b, 0) for b in CONDITIONAL_BLOCKS),
        "extension": sum(counts.get(b, 0) for b in EXTENSION_BLOCKS),
    }
    for k, n in exp_totals.items():
        if totals[k] != n:
            errs.append(f"total {k}: {totals[k]} != {n}")
    return errs


def summary_text(jobs: list[dict[str, Any]], cfg: dict[str, Any], blocks: Iterable[str] | None = None,
                 res: Resolutions | None = None) -> str:
    counts = block_counts(jobs)
    lanes = sorted({j["lane"] for j in jobs})
    lines = ["block  runs  held  " + "  ".join(f"{ln:>14}" for ln in lanes) + "   (est. hours per lane)"]
    for block in ALL_BLOCKS:
        bj = [j for j in jobs if j["block"] == block]
        if not bj:
            continue
        held = sum(j["status"] == "held" for j in bj)
        hours = [sum(j["est_minutes"] for j in bj if j["lane"] == ln) / 60 for ln in lanes]
        lines.append(f"{block:<5} {len(bj):>5} {held:>5}  " + "  ".join(f"{h:>14.1f}" for h in hours))
    core = sum(counts.get(b, 0) for b in CORE_BLOCKS)
    stretch = sum(counts.get(b, 0) for b in STRETCH_BLOCKS)
    cond = sum(counts.get(b, 0) for b in CONDITIONAL_BLOCKS)
    ext = sum(counts.get(b, 0) for b in EXTENSION_BLOCKS)
    ac = {b: k for b, k in alias_counts(cfg, res).items() if k and counts.get(b)}
    n_alias = sum(ac.values())
    note = (f" (= {core + n_alias} cells; " + ", ".join(f"{k} {b} cells are existing runs of other blocks" for b, k in ac.items())
            + ")" if n_alias else "")
    lines.append(f"core (A1-A7, N1-N4, N6-N15): {core}{note}   stretch (S1-S6): {stretch}   conditional (N5): {cond}   "
                 f"extension (D1-D7): {ext}   all: {len(jobs)}")
    for ln in lanes:
        lj = [j for j in jobs if j["lane"] == ln]
        lines.append(f"lane {ln}: {len(lj)} jobs, {sum(j['est_minutes'] for j in lj) / 60:.1f} est. GPU-hours "
                     f"(serial; divide by the lane's concurrency)")
    status = Counter(j["status"] for j in jobs)
    lines.append("status: " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())))
    mism = check_counts(jobs, cfg, blocks, res)
    scope = f"filtered to blocks {sorted(blocks)}: " if blocks is not None else ""
    lines.append(scope + ("counts: OK (match grid.yaml expected_counts/expected_totals)" if not mism
                          else "COUNT MISMATCH: " + "; ".join(mism)))
    return "\n".join(lines)


# --------------------------------------------------------------------------- io


def write_jobs(jobs: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, separators=(",", ":"), sort_keys=False) + "\n")


def read_jobs(path: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                jobs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
    return jobs


def parse_hashes_txt(path: Path) -> dict[str, str]:
    """sha256sum format: '<sha256>  <path>' (also accepts '<path>  <sha256>' and '<path>: <sha256>')."""
    out: dict[str, str] = {}
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[\s:]+", line) if p]
        if len(parts) != 2:
            raise ValueError(f"{path}:{n}: expected '<sha256>  <path>', got {raw!r}")
        a, b = parts
        if SHA256_RE.match(a):
            sha, rel = a, b
        elif SHA256_RE.match(b):
            sha, rel = b, a
        else:
            raise ValueError(f"{path}:{n}: no sha256 in {raw!r}")
        rel = rel.lstrip("*").lstrip("./")
        if rel in out and out[rel] != sha:
            raise ValueError(f"{path}:{n}: conflicting sha for {rel}")
        out[rel] = sha
    return out


def merge_statuses(old_jobs: list[dict[str, Any]], new_jobs: list[dict[str, Any]],
                   cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Carry statuses from an existing jobs file onto a regenerated grid (keyed by job_id).

    Jobs that left the queue (claimed/running/uploading/done/failed) keep their status. A job the
    operator held by hand (held without a placeholder and outside held_blocks) stays held.
    Placeholder holds and collision cancellations are recomputed by the generator.
    """
    placeholders = set(cfg["placeholders"].values())
    held_blocks = set(cfg.get("held_blocks", []))
    old_by_id = {j["job_id"]: j for j in old_jobs}
    mapping: list[dict[str, Any]] = []
    for job in new_jobs:
        old = old_by_id.get(job["job_id"])
        if old is None:
            mapping.append({"job_id": job["job_id"], "old_run_id": None, "new_run_id": job["run_id"]})
            continue
        if old["status"] in STICKY_STATUSES:
            job["status"] = old["status"]
        elif (old["status"] == "held" and job["status"] == "queued"
              and old["condition"] not in placeholders and old["block"] not in held_blocks):
            job["status"] = "held"
        if old["run_id"] != job["run_id"]:
            mapping.append({"job_id": job["job_id"], "old_run_id": old["run_id"], "new_run_id": job["run_id"]})
    new_ids = {j["job_id"] for j in new_jobs}
    for jid in old_by_id.keys() - new_ids:
        mapping.append({"job_id": jid, "old_run_id": old_by_id[jid]["run_id"], "new_run_id": None})
    return mapping


def fill_missing_config_hashes(res: Resolutions, cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> list[str]:
    """Add per-pair config hashes for (model, dataset) pairs a per-pair table lacks (a model added after
    bind-masks, e.g. resnet50_ssl4eo for S4). Existing entries are never touched, so no existing run_id
    moves; returns the keys added."""
    if not isinstance(res.config_hash, dict):
        return []
    from geocv.config import config_hash as harness_config_hash

    added: list[str] = []
    for m in list(cfg["models"]["core"]) + list(cfg["models"]["stretch"]):
        for d in list(cfg["datasets"]["core"]) + list(cfg["datasets"]["stretch"]) + list(cfg["datasets"].get("extension") or []):
            key = f"{m}/{d}"
            if key in res.config_hash:
                continue
            if (repo_root / "configs" / "models" / f"{m}.yaml").is_file() and \
                    (repo_root / "configs" / "datasets" / f"{d}.yaml").is_file():
                res.config_hash[key] = harness_config_hash(repo_root, m, d)
                added.append(key)
    return added


def regenerate(jobs_path: Path, cfg: dict[str, Any], res: Resolutions, command: str,
               lane_overrides: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rebuild the grid from (cfg, res), merge statuses from the existing file, write everything."""
    added = fill_missing_config_hashes(res, cfg)
    if added:
        print(f"config_hash: added per-pair entries for new pairs {added} (existing entries unchanged)")
    old_jobs = read_jobs(jobs_path) if jobs_path.exists() else []
    if lane_overrides is None and old_jobs:
        # keep the lanes the existing file carries (a later lane change may have moved a model)
        lane_overrides = {}
        for j in old_jobs:
            lane_overrides.setdefault(j["model"], j["lane"])
    grid = Grid(cfg, res, lane_overrides)
    new_jobs = grid.build()
    mapping = merge_statuses(old_jobs, new_jobs, cfg) if old_jobs else []
    errs = validate_jobs(new_jobs, cfg)
    if res.blocks is not None:
        errs += check_counts(new_jobs, cfg, res.blocks, res)
    if errs:
        raise RuntimeError("regenerated grid is invalid:\n" + "\n".join(errs[:20]))
    write_jobs(new_jobs, jobs_path)
    res.save(resolutions_path(jobs_path))
    if mapping:
        stamp = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        with open(remap_path(jobs_path), "a", encoding="utf-8") as fh:
            for rec in mapping:
                fh.write(json.dumps({"ts": stamp, "command": command, **rec}, separators=(",", ":")) + "\n")
    return new_jobs, mapping


# --------------------------------------------------------------------------- CLI


def _parse_lane_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--lane expects model=lane, got {item!r}")
        m, lane = item.split("=", 1)
        out[m.strip()] = lane.strip()
    return out


def _config_hash_arg(value: str, cfg: dict[str, Any], repo_root: Path) -> str | dict[str, str]:
    """`auto` -> {model/dataset: geocv.config.config_hash(repo_root, model, dataset)} for every pair the
    grid can emit; anything else is used verbatim for every job."""
    if value != "auto":
        return value
    from geocv.config import config_hash as harness_config_hash

    models = list(cfg["models"]["core"]) + list(cfg["models"]["stretch"])
    datasets = list(cfg["datasets"]["core"]) + list(cfg["datasets"]["stretch"]) + list(cfg["datasets"].get("extension") or [])
    table: dict[str, str] = {}
    for m in models:
        for d in datasets:
            model_yaml = repo_root / "configs" / "models" / f"{m}.yaml"
            ds_yaml = repo_root / "configs" / "datasets" / f"{d}.yaml"
            if model_yaml.is_file() and ds_yaml.is_file():
                table[f"{m}/{d}"] = harness_config_hash(repo_root, m, d)
    if not table:
        raise SystemExit(f"--config-hash auto: no configs/models/*.yaml + configs/datasets/*.yaml pairs under {repo_root}")
    return table


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    res = Resolutions.load(resolutions_path(out))
    live = out.with_name("grid.jsonl")
    if args.block and not resolutions_path(out).exists() and live != out and resolutions_path(live).exists():
        # A new block file next to the live grid (N6 added later, N7/N8): take its worst-noise / lr decisions,
        # so the block's run_ids and its N6/N8 aliases (N2 cells exist only after resolve-worst) match the live grid.
        lr = Resolutions.load(resolutions_path(live))
        res.worst, res.lr_picks = dict(lr.worst), dict(lr.lr_picks)
        print(f"resolutions: worst {res.worst} and lr_picks {res.lr_picks} taken from {resolutions_path(live)}")
    if args.config_hash:
        res.config_hash = _config_hash_arg(args.config_hash, cfg, Path(args.config).resolve().parents[1])
    if args.block:
        bad = sorted(set(args.block) - set(ALL_BLOCKS))
        if bad:
            raise SystemExit(f"--block: unknown blocks {bad} (known: {', '.join(ALL_BLOCKS)})")
        res.blocks = sorted(set(args.block))
    lanes = _parse_lane_overrides(args.lane) or None
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use a resolve-* command to update it, or --force to regenerate")
    jobs, mapping = regenerate(out, cfg, res, "generate", lanes if lanes is not None else {})
    print(summary_text(jobs, cfg, res.blocks, res))
    print(f"wrote {len(jobs)} jobs to {out}; resolutions in {resolutions_path(out)}")
    if mapping:
        print(f"{len(mapping)} run_id changes appended to {remap_path(out)}")
    return 0


def _load_jobs_or_build(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = load_config(args.config)
    if args.jobs:
        return read_jobs(Path(args.jobs)), cfg
    return Grid(cfg).build(), cfg


def _block_filter(args: argparse.Namespace) -> list[str] | None:
    """The block filter a jobs file was generated with (its resolutions record), else None."""
    if not args.jobs:
        return None
    return Resolutions.load(resolutions_path(Path(args.jobs))).blocks


def _resolutions_of(args: argparse.Namespace) -> Resolutions:
    """The resolutions record of --jobs (empty = unresolved for the in-memory grid)."""
    return Resolutions.load(resolutions_path(Path(args.jobs))) if args.jobs else Resolutions()


def cmd_summary(args: argparse.Namespace) -> int:
    jobs, cfg = _load_jobs_or_build(args)
    blocks = _block_filter(args)
    res = _resolutions_of(args)
    print(summary_text(jobs, cfg, blocks, res))
    mism = check_counts(jobs, cfg, blocks, res)
    if mism:
        print("ASSERTION FAILED: " + "; ".join(mism), file=sys.stderr)
        return 1
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    jobs, cfg = _load_jobs_or_build(args)
    errs = validate_jobs(jobs, cfg) + check_counts(jobs, cfg, _block_filter(args), _resolutions_of(args))
    if errs:
        print("\n".join(errs))
        return 1
    print(f"{len(jobs)} jobs valid")
    return 0


def cmd_resolve_worst(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    jobs_path = Path(args.jobs)
    if not jobs_path.exists():
        raise SystemExit(f"{jobs_path} not found; run generate first")
    res = Resolutions.load(resolutions_path(jobs_path))
    types = list(cfg["noise_types"])
    if args.ranking:
        ranking = [t.strip() for t in args.ranking.split(",")]
    else:
        if not args.type:
            raise SystemExit("--type <t> (and optionally --second <t2>) or --ranking a,b,c,d is required")
        ranking = [args.type] + ([args.second] if args.second else [])
    bad = [t for t in ranking if t not in types]
    if bad or len(set(ranking)) != len(ranking):
        raise SystemExit(f"ranking must be distinct types from {types}, got {ranking}")
    datasets = [args.dataset] if args.dataset else list(cfg["datasets"]["core"])
    for d in datasets:
        if d not in cfg["datasets"]["core"]:
            raise SystemExit(f"unknown core dataset {d}")
        res.worst[d] = ranking
    jobs, mapping = regenerate(jobs_path, cfg, res, f"resolve-worst {' '.join(datasets)}={','.join(ranking)}")
    still = [j for j in jobs if j["condition"] in set(cfg["placeholders"].values())]
    print(f"worst-noise ranking set for {datasets}: {ranking}")
    print(f"{len(mapping)} run_id changes; {len(still)} placeholder jobs still held"
          + (" (rank 2 or other dataset unresolved)" if still else ""))
    return 0


def cmd_resolve_lr(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    jobs_path = Path(args.jobs)
    if not jobs_path.exists():
        raise SystemExit(f"{jobs_path} not found; run generate first")
    res = Resolutions.load(resolutions_path(jobs_path))
    allowed: dict[str, set[Fraction]] = {
        "dinov3_lvd": {Fraction(1)} | {parse_mult(x) for x in cfg["lr_mults"]["pick"]},
        cfg["blocks"]["a6_model"]: {parse_mult(x) for x in cfg["lr_mults"]["a6_pick"]},
        cfg["blocks"]["s5_model"]: {parse_mult(x) for x in cfg["lr_mults"]["s5_pick"]},   # S5
    }
    if args.model not in allowed:
        raise SystemExit(f"--model must be one of {sorted(allowed)} (models with an lr pick)")
    mult = parse_mult(args.lr_mult)
    if mult not in allowed[args.model]:
        raise SystemExit(f"--lr-mult must be one of the pick arms {sorted(str(x) for x in allowed[args.model])}")
    datasets = [args.dataset] if args.dataset else list(cfg["datasets"]["core"])
    for d in datasets:
        if d not in cfg["datasets"]["core"]:
            raise SystemExit(f"unknown core dataset {d}")
        res.lr_picks[f"{args.model}/{d}"] = str(mult)
    jobs, mapping = regenerate(jobs_path, cfg, res, f"resolve-lr {args.model} {' '.join(datasets)}=x{mult}")
    cancelled = [j["job_id"] for j in jobs if j["status"] == "cancelled"]
    print(f"lr pick x{mult} applied to {args.model} on {datasets}; {len(mapping)} run_id changes")
    if cancelled:
        print("cancelled as duplicates of a finished lr-pick run (same run_id): " + ", ".join(cancelled))
    return 0


def cmd_bind_masks(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    jobs_path = Path(args.jobs)
    if not jobs_path.exists():
        raise SystemExit(f"{jobs_path} not found; run generate first")
    res = Resolutions.load(resolutions_path(jobs_path))
    hashes_file = Path(args.hashes)
    res.hashes = parse_hashes_txt(hashes_file)
    res.hashes_source = str(hashes_file)
    if args.config_hash:
        res.config_hash = _config_hash_arg(args.config_hash, cfg, Path(args.config).resolve().parents[1])
    # binding a later block fragment without per-pair config hashes would keep the placeholder hash, so
    # its run_ids would differ from the ones the harness recomputes (N13 was bound that way). Refuse.
    if set(res.blocks or []) & set(INDEX_TAIL_BLOCKS) and not isinstance(res.config_hash, dict):
        raise SystemExit("later block fragments need per-pair config hashes: bind-masks --config-hash auto")
    fill_missing_config_hashes(res, cfg)
    grid = Grid(cfg, res)
    probe = grid.build()
    placeholders = set(cfg["placeholders"].values())
    missing: Counter[str] = Counter()
    for job in probe:
        if job["condition"] in placeholders:
            continue
        for p in grid.artefact_paths(job):
            if p not in res.hashes:
                missing[p] += 1
    if missing and not args.allow_missing:
        print(f"{len(missing)} artefact paths named by grid.yaml `artefacts` are missing from {hashes_file}:",
              file=sys.stderr)
        for p, n in sorted(missing.items())[:40]:
            print(f"  {p}  ({n} jobs)", file=sys.stderr)
        print("fix the patterns in grid.yaml or the generator's file names, or pass --allow-missing",
              file=sys.stderr)
        return 1
    jobs, mapping = regenerate(jobs_path, cfg, res, f"bind-masks {hashes_file}")
    bound = sum(1 for j in jobs if grid.artefact_shas(j) != (None, None))
    print(f"bound {len(res.hashes)} hashes from {hashes_file}; {bound} jobs carry a mask/subset sha; "
          f"{len(mapping)} run_id changes appended to {remap_path(jobs_path)}")
    if missing:
        print(f"WARNING: {sum(missing.values())} jobs over {len(missing)} paths remain unbound (null sha)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="grid.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to grid.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write jobs.jsonl")
    g.add_argument("--out", required=True, help="output jobs.jsonl")
    g.add_argument("--lane", action="append", metavar="MODEL=LANE", help="override a model's lane")
    g.add_argument("--config-hash", help="replace the placeholder config hash ('auto' = per model/dataset from geocv.config)")
    g.add_argument("--force", action="store_true", help="overwrite an existing jobs file")
    g.add_argument("--block", action="append", metavar="BLOCK",
                   help="write only these blocks (repeatable; kept in the resolutions record so bind-masks / "
                        "resolve-* on that file keep the filter), e.g. --block S4 for fleet/queues/grid_s4.jsonl")
    g.set_defaults(func=cmd_generate)

    s = sub.add_parser("summary", help="block counts table; asserts the plan totals")
    s.add_argument("--jobs", help="jobs.jsonl to summarise (default: generate in memory)")
    s.set_defaults(func=cmd_summary)

    v = sub.add_parser("validate", help="validate every job against the job schema")
    v.add_argument("--jobs", help="jobs.jsonl to validate (default: generate in memory)")
    v.set_defaults(func=cmd_validate)

    w = sub.add_parser("resolve-worst", help="replace WORST placeholders with the C11 ranking")
    w.add_argument("--jobs", required=True)
    w.add_argument("--type", help="rank-1 (worst) L2 type")
    w.add_argument("--second", help="rank-2 type (A6 'two worst'); ranks 3-4 then go to the X6 tail")
    w.add_argument("--ranking", help="full ranking 'a,b,c,d' instead of --type/--second")
    w.add_argument("--dataset", help="apply to one dataset only (default: both core datasets)")
    w.set_defaults(func=cmd_resolve_worst)

    r = sub.add_parser("resolve-lr", help="apply the LVD or A6 lr pick to the dependent jobs")
    r.add_argument("--jobs", required=True)
    r.add_argument("--model", required=True, help="dinov3_lvd, resnet50 (A6 random init) or vitl_random (S5)")
    r.add_argument("--lr-mult", required=True, help="picked multiplier: 1/3, 1 or 3 (vitl_random: 1, 3 or 10)")
    r.add_argument("--dataset", help="apply to one dataset only (default: both core datasets)")
    r.set_defaults(func=cmd_resolve_lr)

    b = sub.add_parser("bind-masks", help="fill mask_sha/subset_sha from configs/hashes.txt and recompute run_ids")
    b.add_argument("hashes", help="configs/hashes.txt (sha256sum format)")
    b.add_argument("--jobs", required=True)
    b.add_argument("--config-hash", help="also set the frozen harness config hash ('auto' = per model/dataset pair "
                                         "via python -m geocv.config --hash --model M --dataset D)")
    b.add_argument("--allow-missing", action="store_true", help="proceed when some artefacts are not listed")
    b.set_defaults(func=cmd_bind_masks)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
