"""Collect finished runs into MANIFEST.csv and the per-cell tables.

Reads every ``<results>/<run_id>/`` that holds ``metrics.json``: ``job.json`` (written by the
fleet server, cell identity), ``manifest.json`` (hardware), ``metrics.json`` (test metrics) and
``curves.csv`` (memorisation at the best checkpoint). The fleet DB (``fleet/fleet.db``, opened
read-only) fills in any identity field a run directory lacks and adds the job status and
finish time; a run whose job.json disagrees with the DB on its cell identity is reported.

Outputs:
  <results>/MANIFEST.csv      one row per run directory (all job fields, lane, gpu_name, test mIoU,
                              per-class IoU, boundary mIoU, val at best, stop/best epoch, wall, peak
                              memory, memorisation at best) plus ``analysis`` / ``exclude_reason``
  <tables>/paired.csv         analysed runs with the paired drop against the same-seed clean run
  <tables>/paired_later.csv  the same for the later blocks switched in (N16, N18), kept apart (split_later)
  <tables>/cells.csv          per cell: n, mean +- 95% t-CI (df = n - 1) of mIoU, paired drop, retention
  <tables>/iqm.csv            GB-2 normalised IQM with stratified bootstrap CI (ours and GB-2)
  <tables>/warnings.txt       everything the loader had to resolve or could not

mIoU values in metrics.json are fractions in [0, 1]; mIoU and drops are reported in points.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import yaml

from .constants import (DATASETS, EXCLUDED_BLOCKS, GB2_BACKBONE, MATCHED_ARMS, MATCHED_LR, NORMALIZER,
                        OVERRIDE_DEFAULTS, OVERRIDES_IGNORED, OWN_CLEAN_KEYS, OWN_VARIANT_BLOCKS, PLANNED_SEEDS,
                        LATER_BLOCKS)
from .stats import t_ci

# The run grid (src/geocv/grid.py reads the same file): the source of every fixed learning rate (main_lr_mults).
GRID_YAML = Path(__file__).resolve().parents[1] / "configs" / "grid.yaml"

IDENTITY = ("model", "dataset", "condition", "level", "seed", "block", "overrides")
JOB_FIELDS = ("job_id", "block", "model", "dataset", "condition", "level", "seed", "noise_seed", "lane",
              "priority", "mask_sha", "subset_sha", "attempt", "worker_id")
MANIFEST_FIELDS = ("git_commit", "config_hash", "host", "gpu_name", "gpu_variant",
                   "driver", "torch", "cuda", "cudnn", "precision", "compile", "deterministic", "mem_fraction",
                   "slots_on_host", "clock_cap", "wall_min", "peak_mem_gb", "alloc_conf")
METRIC_FIELDS = ("test_miou", "boundary_miou_d", "boundary_miou_2pct", "boundary_d_px", "val_miou_noisy_at_best",
                 "val_miou_clean_at_best", "stop_epoch", "best_epoch", "n_val_checks", "n_params",
                 "n_trainable_params", "val_target")
CURVE_FIELDS = ("mem_rate_at_best", "train_iou_clean_at_best", "train_iou_noisy_at_best", "mem_rate_last",
                "mem_rate_per_class_at_best")
DB_FIELDS = ("db_status", "finished_at")
MAX_CLASSES = 13
CLASS_COLS = [f"iou_c{k}" for k in range(MAX_CLASSES)]
RUN_COLUMNS = ["run_id", *JOB_FIELDS, "variant", "overrides", *METRIC_FIELDS, *CLASS_COLS, *CURVE_FIELDS,
               *MANIFEST_FIELDS, *DB_FIELDS, "done", "analysis", "exclude_reason"]
KEY = ["model", "dataset", "condition", "level", "variant", "seed"]


# ------------------------------------------------------------------ variants

def _mult(text: Any) -> float:
    """'1/3' -> 0.3333 (4 dp, as grid.py mult_float writes lr_mult into every job)."""
    return round(float(Fraction(str(text).strip())), 4)


def grid_main_lr_mults(grid: Path | dict[str, Any] | None = GRID_YAML) -> dict[tuple[str, str], float]:
    """Main-arm lr multiplier per (model, dataset) where configs/grid.yaml fixes it, multipliers other than 1 only.

    D-block datasets (``blocks.d_blocks``): ``blocks.d_regrid_lr``, the rate of the core / real / dec sub-blocks (LVD x1/3;
    the 'mlr' sub-block is the other rate). Core datasets (``datasets.core``): ``blocks.n7_regrid_lr``, the fixed A1 rate
    every re-grid block carries (N7 / N9 / N10 / N11 / N15; N12 and N14 repeat it as n12_regrid_lr / n14_regrid_lr, which
    must agree: a disagreement is an error, since the main arm would differ between blocks).
    """
    if grid is None:
        return {}
    cfg = grid if isinstance(grid, dict) else yaml.safe_load(Path(grid).read_text())
    b = cfg.get("blocks") or {}
    out: dict[tuple[str, str], float] = {}
    for ds in (b.get("d_blocks") or {}).values():
        for m, x in (b.get("d_regrid_lr") or {}).items():
            out[(str(m), str(ds))] = _mult(x)
    core = {str(m): _mult(x) for m, x in (b.get("n7_regrid_lr") or {}).items()}
    for key in ("n12_regrid_lr", "n14_regrid_lr"):
        other = {str(m): _mult(x) for m, x in (b.get(key) or {}).items()}
        if other and other != core:
            raise ValueError(f"grid.yaml blocks.{key} {other} disagrees with blocks.n7_regrid_lr {core}: the main arm of a "
                             "model would differ between blocks on the core datasets")
    for ds in (cfg.get("datasets") or {}).get("core") or DATASETS:
        for m, v in core.items():
            out[(m, str(ds))] = v
    return {k: v for k, v in out.items() if abs(v - 1.0) >= 5e-4}


def main_lr_mults(decisions: Path | None, grid: Path | dict[str, Any] | None = GRID_YAML) -> dict[tuple[str, str], float]:
    """Main-arm lr multiplier per (model, dataset); a (model, dataset) not listed has its main arm at x1.

    The D-block datasets always take the rate configs/grid.yaml fixes (``grid_main_lr_mults``: d_regrid_lr, LVD x1/3),
    with or without a decisions directory, because no decision ever moves it. On the core datasets the applied picks of
    ``<decisions>/lr_<model>.json`` are authoritative (an A6 pick file is an ablation's own rate and skipped); a model the
    files do not decide takes the grid's n7_regrid_lr (LVD x1/3, the rate the re-grid blocks carry). Without a decisions
    directory the core datasets have every model's main multiplier at 1 (the synthetic trees of tests/metrics).
    """
    fixed = grid_main_lr_mults(grid)
    core = set(DATASETS)
    if grid is not None:
        cfg = grid if isinstance(grid, dict) else yaml.safe_load(Path(grid).read_text())
        core = set((cfg.get("datasets") or {}).get("core") or DATASETS)
    if decisions is None or not decisions.is_dir():
        return {k: v for k, v in fixed.items() if k[1] not in core}
    out = dict(fixed)
    for f in sorted(decisions.glob("lr_*.json")):
        if "_a6" in f.stem:  # A6 is an ablation's own lr pick, not a main-grid lr
            continue
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        for ds, rec in d.items():
            if isinstance(rec, dict) and rec.get("applied") and "pick" in rec and "model" in rec:
                out[(rec["model"], ds)] = round(float(Fraction(str(rec["pick"]))), 4)
    return out


def variant_key(overrides: dict[str, Any] | None, model: str | None = None, dataset: str | None = None,
                lr_main: dict[tuple[str, str], float] | None = None) -> str:
    """Canonical ablation tag: non-default overrides, sorted, 'k=v;k=v'; '' = main grid.

    The default for ``lr_mult`` is the model's main-grid multiplier (e.g. 1/3 for DINOv3-LVD),
    so LVD's main runs at lr x1/3 get variant '' and its lr x1 run gets 'lr_mult=1'.
    """
    defaults = dict(OVERRIDE_DEFAULTS)
    if lr_main and (model, dataset) in lr_main:
        defaults["lr_mult"] = lr_main[(model, dataset)]
    parts = []
    for k, v in sorted((overrides or {}).items()):
        if k in OVERRIDES_IGNORED:
            continue
        if k in defaults and _same(v, defaults[k]):
            continue
        if k not in defaults and (v is None or v is False):
            continue
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        parts.append(f"{k}={str(v).lower() if isinstance(v, bool) else v}")
    return ";".join(parts)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b or a == b and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 5e-4
    return a == b


def own_clean(variant: str) -> bool:
    """True if the variant changes the clean model too, so it has (and pairs with) its own clean arm."""
    return bool(baseline_variant(variant))


def matched_arm(block: Any, model: str, variant: str) -> str:
    """Name of the matched-rate arm a run belongs to ('N6 matched lr', '<decoder block> matched lr' for N7 / N9 / N10 /
    N11 / N15, 'N8 matched lr', 'N12 matched lr', '<D block> matched lr' for the D-block mlr sub-block), by block (the
    arm's block or the blocks it reuses), else ''. Runs of an arm pair with the clean run of their own variant."""
    for arm in MATCHED_ARMS:
        if model == arm["model"] and variant == arm["variant"] and (block == arm["block"] or block in arm["reused_blocks"]):
            return str(arm["arm"])
    return ""


def in_matched_lr(block: Any, model: str, variant: str) -> bool:
    """True for a run of the N6 matched-lr arm (by block: N6, or the N1/N2 runs N6 reuses)."""
    return matched_arm(block, model, variant) == "N6 matched lr"


def baseline_variant(variant: str) -> str:
    """Variant of the clean baseline: only the override parts that change the clean model."""
    return ";".join(p for p in variant.split(";") if p and p.split("=")[0] in OWN_CLEAN_KEYS)


def job_rows(jobs: list[dict[str, Any]], lr_main: dict[tuple[str, str], float] | None = None,
             miou: float = float("nan")) -> pd.DataFrame:
    """Run rows (RUN_COLUMNS, analysis True) for job dicts that have no run directory yet: the fleet DB's queued jobs or a
    grid file's jobs. ``variant`` follows ``variant_key`` exactly as ``load_runs`` computes it for a finished run, so
    ``paired_table`` shows how each job WILL be paired once it has run; ``test_miou`` is ``miou`` (NaN by default)."""
    rows = []
    for j in jobs:
        ov = j.get("overrides") or {}
        if isinstance(ov, str):
            ov = json.loads(ov or "{}")
        row: dict[str, Any] = {c: np.nan for c in RUN_COLUMNS}
        row.update({k: j.get(k, "") for k in JOB_FIELDS})
        row.update(run_id=str(j.get("run_id") or j.get("job_id")), block=str(j.get("block") or ""), seed=int(j["seed"]),
                   overrides=json.dumps(ov, sort_keys=True), variant=variant_key(ov, j["model"], j["dataset"], lr_main),
                   test_miou=miou, done=False, analysis=True, exclude_reason="", db_status=str(j.get("status", "")))
        rows.append(row)
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


# ------------------------------------------------------------------ loading

def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except json.JSONDecodeError:
        return {}


def read_db_jobs(db_path: Path | None) -> dict[str, dict[str, Any]]:
    """jobs table keyed by run_id, read-only (``mode=ro`` URI; never writes). {} if absent."""
    if db_path is None or not Path(db_path).exists():
        return {}
    con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True, timeout=30)
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT job_id, run_id, block, model, dataset, condition, level, seed, noise_seed, "
                           "overrides, lane, priority, mask_sha, subset_sha, attempt, worker_id, status, "
                           "finished_at FROM jobs").fetchall()
    finally:
        con.close()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = dict(r)
        try:
            d["overrides"] = json.loads(d["overrides"] or "{}")
        except json.JSONDecodeError:
            d["overrides"] = {}
        # several jobs can share a run_id only if they are the same cell; keep the done one
        if d["run_id"] not in out or d["status"] == "done":
            out[d["run_id"]] = d
    return out


def _identity(run_dir: Path, sources: list[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for src in sources:
        for scope in (src, src.get("job") if isinstance(src.get("job"), dict) else {}):
            for k in (*IDENTITY, *JOB_FIELDS):
                if k not in found and k in scope and scope[k] is not None:
                    found[k] = scope[k]
    missing = [k for k in IDENTITY if k not in found and k not in ("block", "overrides")]
    if missing:
        raise ValueError(f"{run_dir.name}: cannot determine {missing}; the run directory needs job.json "
                         "(or the run_id in the fleet DB, or these keys in manifest.json / metrics.json)")
    return found


def _curve_at_best(run_dir: Path, best_epoch: Any) -> dict[str, float]:
    out: dict[str, Any] = {k: float("nan") for k in CURVE_FIELDS}
    out["mem_rate_per_class_at_best"] = ""
    f = run_dir / "curves.csv"
    if not f.exists():
        return out
    try:
        c = pd.read_csv(f)
    except Exception:  # noqa: BLE001 - partial file of a running job
        return out
    if c.empty or "epoch" not in c:
        return out
    if "memorisation_rate" in c:
        out["mem_rate_last"] = float(c["memorisation_rate"].iloc[-1])
    try:
        b = c[c["epoch"] == int(best_epoch)]
    except (TypeError, ValueError):
        b = c.iloc[0:0]
    if len(b):
        r = b.iloc[-1]
        out["mem_rate_at_best"] = float(r.get("memorisation_rate", np.nan))
        out["train_iou_clean_at_best"] = float(r.get("train_iou_vs_clean", np.nan))
        out["train_iou_noisy_at_best"] = float(r.get("train_iou_vs_noisy", np.nan))
        pc = r.get("memorisation_rate_per_class", "")
        out["mem_rate_per_class_at_best"] = pc if isinstance(pc, str) and pc not in ("{}", "nan") else ""
    return out


def load_runs(results_dir: Path, require_done: bool = True, on_duplicate: str = "latest",
              db_path: Path | None = None, decisions: Path | None = None,
              exclude_blocks: tuple[str, ...] = EXCLUDED_BLOCKS) -> tuple[pd.DataFrame, list[str]]:
    """One row per run directory (all of them, for MANIFEST.csv). Returns (runs, warnings).

    ``analysis`` is True for the rows the tables use: DONE present, block not excluded, and,
    among duplicates of the same cell and seed, the newest directory (or an error with
    ``on_duplicate='error'``).
    """
    warns: list[str] = []
    rows: list[dict[str, Any]] = []
    db = read_db_jobs(db_path)
    lr_main = main_lr_mults(decisions)
    dirs = sorted(p for p in results_dir.iterdir()
                  if p.is_dir() and ".superseded." not in p.name and (p / "metrics.json").exists())
    for d in dirs:
        done = (d / "DONE").exists()
        met, man, job = _read_json(d / "metrics.json"), _read_json(d / "manifest.json"), _read_json(d / "job.json")
        dbj = db.get(d.name, {})
        ident = _identity(d, [job, dbj, man, met])
        if job and dbj:
            diff = [k for k in ("model", "dataset", "condition", "level", "seed")
                    if k in job and k in dbj and str(job[k]) != str(dbj[k])]
            if diff:
                warns.append(f"{d.name}: job.json and fleet DB disagree on {diff}; job.json used")
        row: dict[str, Any] = {"run_id": d.name, "done": done}
        for k in JOB_FIELDS:
            row[k] = ident.get(k, dbj.get(k, ""))
        row["block"] = ident.get("block", "") or ""
        row["seed"] = int(ident["seed"])
        ov = ident.get("overrides") or {}
        row["overrides"] = json.dumps(ov, sort_keys=True)
        row["variant"] = variant_key(ov, row["model"], row["dataset"], lr_main)
        for k in METRIC_FIELDS:
            row[k] = met.get(k, np.nan)
        pc = met.get("per_class_iou") or {}
        for k in range(MAX_CLASSES):
            row[f"iou_c{k}"] = pc.get(str(k), pc.get(k, np.nan))
        row.update(_curve_at_best(d, met.get("best_epoch")))
        for k in MANIFEST_FIELDS:
            v = man.get(k, met.get(k, np.nan))
            row[k] = json.dumps(v, sort_keys=True) if isinstance(v, dict) else v
        row["db_status"] = dbj.get("status", "")
        row["finished_at"] = dbj.get("finished_at", "")
        reason = ""
        if not done and require_done:
            reason = "no DONE file"
        elif row["block"] in exclude_blocks:
            reason = f"block {row['block']} (probe/timing run)" if row["block"] == "Q0" else \
                f"block {row['block']} (later block not switched into the analysis, constants.LATER_BLOCKS_IN_ANALYSIS)"
        row["exclude_reason"] = reason
        row["_mtime"] = (d / "DONE").stat().st_mtime if done else d.stat().st_mtime
        rows.append(row)
    runs = pd.DataFrame(rows, columns=[c for c in RUN_COLUMNS if c != "analysis"] + ["_mtime"])
    if runs.empty:
        runs["analysis"] = pd.Series(dtype=bool)
        return runs.drop(columns="_mtime"), warns
    ok = runs["exclude_reason"] == ""
    # duplicates among the rows that can be analysed only: an excluded run (an N17 hardware replicate repeats an analysed
    # cell by design, a Q0 probe) is no duplicate of anything, and must neither warn nor raise under on_duplicate='error'
    dup = runs[ok][runs[ok].duplicated(KEY, keep=False)]
    if len(dup):
        desc = "; ".join(f"{'/'.join(map(str, k))}: {sorted(g['run_id'])}" for k, g in dup.groupby(KEY))
        if on_duplicate == "error":
            raise ValueError(f"duplicate runs for the same cell and seed ({desc}); use --on-duplicate latest")
        keep = runs[ok].sort_values("_mtime").drop_duplicates(KEY, keep="last").index
        stale = runs.index[ok & ~runs.index.isin(keep)]
        runs.loc[stale, "exclude_reason"] = "duplicate of a newer run of the same cell and seed"
        warns.append(f"duplicates resolved by newest DONE: {desc}")
    nodone = sorted(runs.loc[runs["exclude_reason"] == "no DONE file", "run_id"])
    if nodone:
        warns.append(f"{len(nodone)} run directories without DONE (running or failed), kept in MANIFEST, not analysed: "
                     + ", ".join(nodone[:10]) + (" ..." if len(nodone) > 10 else ""))
    runs["analysis"] = runs["exclude_reason"] == ""
    runs = runs.drop(columns="_mtime")
    order = runs.sort_values(["analysis", *KEY], ascending=[False, True, True, True, True, True, True])
    return order.reset_index(drop=True)[RUN_COLUMNS], warns


def hardware_rule_warnings(runs: pd.DataFrame) -> list[str]:
    """Hardware rule: all analysed runs of a model share one GPU class and precision."""
    out = []
    for model, g in runs.groupby("model"):
        combos = g.groupby(["gpu_name", "precision"]).size()
        if len(combos) > 1:
            desc = ", ".join(f"{gpu} / {prec}: {n} runs" for (gpu, prec), n in combos.items())
            out.append(f"hardware rule: {model} ran on more than one GPU class ({desc})")
    return out


# ------------------------------------------------------------------ paired table

def paired_table(runs: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add the clean baseline of each analysed run (same model, dataset, seed).

    Baseline variant: the run's variant reduced to the parts that change the clean model too
    (``baseline_variant``: frozen encoder, random init, RGB bands, a training subset (25 % clean, or the real-pair
    coverage subset 'realcov' of a D-block REAL arm), class weights, the decoder head, the N14 loss), else main ''. Runs
    of a matched-rate arm (``matched_arm``, decided by block: N6, the decoder blocks' matched-rate arms, N8, N12, the
    D-block mlr sub-blocks) pair with the clean run of their own variant and seed and get ``arm`` = '<block> matched lr'.
    Decoder cells carry the variant ``decoder=<impl>`` (plus ``lr_mult`` for the matched arm) and never merge
    with A1 cells, because the decoder override is part of the variant key. Noisy-side treatments keep the main clean
    run: N2's noisy-lr arms (lr_mult), A5 (val_labels), N3 (early_stopping / max_epochs), except the N2 runs a matched-rate
    arm reuses (SAT x1/3 in N6, LVD x1 in N8: the grid's aliases), which pair within their rate like the rest of the arm.
    Runs of an OWN_VARIANT_BLOCKS block (N20) pair with the clean run of their own variant and seed too.
    Columns added: baseline_variant, miou (fraction), clean_miou, drop (points), retention,
    bdrop (boundary-mIoU drop, points), val_drop (clean-val mIoU drop, points). Clean runs get
    NaN drop/retention; noisy runs without a clean baseline are listed in the warnings.
    """
    warns: list[str] = []
    runs = runs[runs["analysis"].astype(bool)] if "analysis" in runs else runs
    clean = runs[runs["condition"] == "clean"].set_index(["model", "dataset", "variant", "seed"])
    out = runs.copy()
    out["miou"] = out["test_miou"]
    cols: dict[str, list[Any]] = {"baseline_variant": [], "clean_miou": [], "clean_bmiou": [], "clean_val": [],
                                  "clean_run_id": []}
    arms = [matched_arm(b, m, v) for b, m, v in zip(out["block"], out["model"], out["variant"])]
    out["arm"] = arms
    for r, arm in zip(out.itertuples(), arms):
        # a run of an OWN_VARIANT_BLOCKS block (N20, the layer ablation) pairs with the clean run of its own
        # variant and seed, like a matched-rate arm: its variant holds freeze_blocks / layer_diag / lr_mult, none of them
        # an OWN_CLEAN_KEYS key, so baseline_variant would send it to the main clean run of another training setup.
        bv = r.variant if (arm or str(r.block) in OWN_VARIANT_BLOCKS) else baseline_variant(r.variant)
        key = (r.model, r.dataset, bv, r.seed)
        base = clean.loc[key] if (r.condition != "clean" and key in clean.index) else None
        if r.condition != "clean" and base is None:
            warns.append(f"{r.run_id}: no clean baseline for {r.model}/{r.dataset}/{bv or 'main'} seed {r.seed}")
        cols["baseline_variant"].append(np.nan if base is None else bv)
        cols["clean_miou"].append(np.nan if base is None else base["test_miou"])
        cols["clean_bmiou"].append(np.nan if base is None else base["boundary_miou_d"])
        cols["clean_val"].append(np.nan if base is None else base["val_miou_clean_at_best"])
        cols["clean_run_id"].append("" if base is None else base["run_id"])
    for k, v in cols.items():
        out[k] = v
    out["drop"] = (out["clean_miou"] - out["miou"]) * 100.0
    out["retention"] = out["miou"] / out["clean_miou"]
    out["bdrop"] = (out["clean_bmiou"] - out["boundary_miou_d"]) * 100.0
    out["val_drop"] = (out["clean_val"] - out["val_miou_clean_at_best"]) * 100.0
    return out.drop(columns=["clean_bmiou", "clean_val"]).reset_index(drop=True), warns


def split_later(paired: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(main rows, later rows) of a paired table. The rows of a later block (constants.LATER_BLOCKS: N16 at level LM,
    N18 with the one-sided operator variants) are paired like every run but kept out of paired.csv and cells.csv, so no
    existing pool (a type ranking, a mean L2 drop, a count of noisy runs, a per-cell loop) can pick them up. Their own
    statistics read them from paired_later.csv (analysis/later_blocks.py)."""
    rev = paired["block"].astype(str).isin(LATER_BLOCKS) if len(paired) else pd.Series(False, index=paired.index)
    return paired[~rev].reset_index(drop=True), paired[rev].reset_index(drop=True)


# ------------------------------------------------------------------ cells

CELL_KEY = ["model", "dataset", "condition", "level", "variant"]


def _ci_cols(prefix: str, x: pd.Series, scale: float = 1.0) -> dict[str, float]:
    a = x.to_numpy(dtype=float) * scale
    m, lo, hi = t_ci(a)
    sd = float(np.nanstd(a, ddof=1)) if np.isfinite(a).sum() >= 2 else float("nan")
    return {f"{prefix}_mean": m, f"{prefix}_sd": sd,
            f"{prefix}_ci": (hi - m) if not math.isnan(hi) else float("nan"), f"{prefix}_lo": lo, f"{prefix}_hi": hi}


def cell_table(paired: pd.DataFrame, planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """Per cell: n, mIoU (points), paired drop (points) and retention, each mean +- 95% t-CI (df = n - 1).

    ``*_ci`` is the half-width (NaN for n < 2). Retention is the mean of per-seed ratios (C28).
    ``complete`` is n >= ``planned`` (5 seeds).
    """
    rows = []
    for key, g in paired.groupby(CELL_KEY, sort=True):
        row = dict(zip(CELL_KEY, key))
        row["n"] = len(g)
        row["n_paired"] = int(g["drop"].notna().sum())
        row["seeds"] = ",".join(str(s) for s in sorted(g["seed"]))
        row["complete"] = bool(len(g) >= planned)
        row.update(_ci_cols("miou", g["miou"], 100.0))
        row.update(_ci_cols("drop", g["drop"].dropna()))
        row.update(_ci_cols("ret", g["retention"].dropna()))
        row.update(_ci_cols("bmiou", g["boundary_miou_d"], 100.0))
        row["bdrop_mean"] = float(g["bdrop"].mean()) if g["bdrop"].notna().any() else float("nan")
        row["mem_rate_mean"] = float(g["mem_rate_at_best"].mean()) if "mem_rate_at_best" in g else float("nan")
        row["stop_epoch_mean"] = float(g["stop_epoch"].mean())
        row["best_epoch_mean"] = float(g["best_epoch"].mean())
        row["blocks"] = ",".join(sorted({str(b) for b in g["block"] if b}))
        row["lanes"] = ",".join(sorted({str(b) for b in g["lane"] if isinstance(b, str) and b})) if "lane" in g else ""
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ IQM

def normalise(score: Any, dataset: str, clip: bool = False) -> np.ndarray:
    """GB-2 normalisation (score - lo) / (hi - lo) with the leaderboard normalizer bounds."""
    lo, hi = NORMALIZER[dataset]
    z = (np.asarray(score, dtype=float) - lo) / (hi - lo)
    return np.clip(z, 0.0, 1.0) if clip else z


def iqm(x: Any) -> float:
    """Interquartile mean: mean of the middle 50% after trimming int(0.25 n) from each end."""
    a = np.sort(np.asarray(x, dtype=float).ravel())
    k = int(0.25 * len(a))
    return float(a[k:len(a) - k].mean())


def stratified_bootstrap_iqm(strata: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0,
                             level: float = 0.95) -> tuple[float, float, float]:
    """IQM of the pooled normalised scores with a percentile CI.

    Each bootstrap replicate resamples the seeds with replacement *within* every dataset
    (the strata), keeping the per-dataset sample sizes, then takes the IQM of the pooled sample.
    """
    arrays = [np.asarray(v, dtype=float) for v in strata.values() if len(v)]
    point = iqm(np.concatenate(arrays))
    rng = np.random.default_rng(seed)
    total = sum(len(a) for a in arrays)
    k = int(0.25 * total)
    draws = np.concatenate([a[rng.integers(0, len(a), (n_boot, len(a)))] for a in arrays], axis=1)
    draws.sort(axis=1)
    boots = draws[:, k:total - k].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return point, float(np.percentile(boots, tail)), float(np.percentile(boots, 100 - tail))


def iqm_table(paired: pd.DataFrame, n_boot: int = 2000, seed: int = 0, clip: bool = False) -> pd.DataFrame:
    """GB-2 normalised IQM per (model, condition, level, variant) over the datasets with normalizer bounds.

    Only groups present on both datasets are pooled (a one-dataset IQM is reported with
    ``datasets`` naming the single stratum).
    """
    rows = []
    sub = paired[paired["dataset"].isin(NORMALIZER)]
    for key, g in sub.groupby(["model", "condition", "level", "variant"], sort=True):
        strata = {ds: normalise(gd["miou"].to_numpy(), ds, clip) for ds, gd in g.groupby("dataset")}
        p, lo, hi = stratified_bootstrap_iqm(strata, n_boot, seed)
        rows.append(dict(zip(["model", "condition", "level", "variant"], key), source="ours", iqm=p,
                         ci_lo=lo, ci_hi=hi, n_scores=sum(len(v) for v in strata.values()),
                         n_per_dataset=";".join(f"{k}:{len(v)}" for k, v in sorted(strata.items())),
                         datasets=",".join(sorted(strata))))
    return pd.DataFrame(rows)


def gb2_iqm_table(csv_path: Path, n_boot: int = 2000, seed: int = 0, clip: bool = False) -> pd.DataFrame:
    """Same IQM from the GB-2 leaderboard CSV (full FT), for the acceptance comparison (C3)."""
    df = pd.read_csv(csv_path, usecols=["dataset", "test metric", "backbone", "Seed"])
    df = df[df["dataset"].isin(NORMALIZER) & df["backbone"].isin(GB2_BACKBONE)]
    rows = []
    for bb, g in df.groupby("backbone"):
        strata = {ds: normalise(gd["test metric"].to_numpy(), ds, clip) for ds, gd in g.groupby("dataset")}
        p, lo, hi = stratified_bootstrap_iqm(strata, n_boot, seed)
        rows.append(dict(model=GB2_BACKBONE[bb], condition="clean", level="clean", variant="",
                         source="gb2_full_ft", iqm=p, ci_lo=lo, ci_hi=hi,
                         n_scores=sum(len(v) for v in strata.values()),
                         n_per_dataset=";".join(f"{k}:{len(v)}" for k, v in sorted(strata.items())),
                         datasets=",".join(sorted(strata))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/ours"))
    ap.add_argument("--out", type=Path, default=None, help="where MANIFEST.csv goes (default: --results)")
    ap.add_argument("--tables", type=Path, default=None, help="table directory (default: <out>/tables)")
    ap.add_argument("--db", type=Path, default=Path("fleet/fleet.db"), help="fleet DB, opened read-only")
    ap.add_argument("--decisions", type=Path, default=Path("results/decisions"))
    ap.add_argument("--gb2-csv", type=Path, default=Path("results/geobench2/main_full_ft.csv"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--clip", action="store_true", help="clip normalised scores to [0, 1]")
    ap.add_argument("--allow-incomplete", action="store_true", help="analyse runs without a DONE file")
    ap.add_argument("--on-duplicate", choices=["error", "latest"], default="latest")
    args = ap.parse_args(argv)
    out = args.out or args.results
    tables = args.tables or out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    runs, warns = load_runs(args.results, require_done=not args.allow_incomplete, on_duplicate=args.on_duplicate,
                            db_path=args.db, decisions=args.decisions)
    analysed = runs[runs["analysis"].astype(bool)]
    warns += hardware_rule_warnings(analysed)
    runs.to_csv(out / "MANIFEST.csv", index=False)
    paired, w2 = paired_table(analysed)
    warns += w2
    paired, later = split_later(paired)   # later blocks (N16, N18): their own table, never paired.csv / cells.csv
    later.to_csv(tables / "paired_later.csv", index=False)
    paired.to_csv(tables / "paired.csv", index=False)
    cell_table(paired).to_csv(tables / "cells.csv", index=False)
    parts = [iqm_table(paired, args.n_boot, clip=args.clip)]
    if args.gb2_csv.exists():
        parts.append(gb2_iqm_table(args.gb2_csv, args.n_boot, clip=args.clip))
    pd.concat([p for p in parts if len(p)], ignore_index=True).to_csv(tables / "iqm.csv", index=False)
    (tables / "warnings.txt").write_text("".join(f"{w}\n" for w in warns))
    for w in warns:
        print("WARNING:", w, file=sys.stderr)
    print(f"{len(runs)} run dirs ({len(analysed)} analysed) -> {out / 'MANIFEST.csv'}, "
          f"{tables}/{{paired,cells,iqm}}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
