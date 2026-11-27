"""Statistics of blocks N16, N17 and N18. One function per table, ``run_all`` for
``analysis.stats run``. Nothing here trains or touches a GPU.

  real_matched_lm      N16: per real-pair dataset, the drop under the real label minus the drop of the simulated arm
                       trained at the measured label mIoU of that pair (level LM), paired by model and seed
                                                                                 -> stats_real_matched_lm.csv
  hardware_replicates  N17: same-seed replicates of N6-contrast cells on a second GPU class against the originals: the
                       hardware term of a clean test mIoU, of a noisy test mIoU and of a paired drop, and the N6
                       contrast on each class alone                              -> stats_hardware_replicates.csv
  operator_variants    N18: the one-sided operator variants against their zero-mean parents at L2, and the type ranking
                       with the variants in place of their parents               -> stats_operator_variants.csv

Where the runs come from. N16 and N18 are switched into the analysis (constants.LATER_BLOCKS_IN_ANALYSIS) and paired by
aggregate.paired_table, but their rows live in paired_later.csv, not paired.csv (aggregate.split_later), so they reach
no other statistic. N17 is never analysed: its runs repeat existing cells, so this module reads them from MANIFEST.csv
(rows of block N17) and joins them with the originals they repeat.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import robustness as RV
from . import stats as ST
from .constants import (CORE_MODELS, DATASET_SHORT, DATASETS, EXT_DATASETS, GFMS_F2, HARDWARE_REPLICATE_BLOCK, MATCHED_LEVEL,
                        NOISE_TYPES, PLANNED_SEEDS, REAL_MATCHED_TYPE, VARIANT_TYPES, gpu_short)

REPO = Path(__file__).resolve().parents[1]
QUEUE_N16 = REPO / "fleet" / "queues" / "grid_n16.jsonl"
ORIGINALS_N17 = REPO / "fleet" / "queues" / "grid_n17.jsonl.originals.json"
N16, N18 = "N16", "N18"
PAIR_DATASETS = tuple((block, ds, tok, real) for block, ds, tok, _label, real in EXT_DATASETS if real)


def _units(df: pd.DataFrame, dataset: str, condition: str, level: str, models: tuple[str, ...], block: str | None = None,
           variant: str | None = None) -> pd.Series:
    """Paired drop per (model, seed) of one cell, indexed 'model/seed'."""
    if df is None or not len(df):
        return pd.Series(dtype=float)
    m = (df["dataset"] == dataset) & (df["condition"] == condition) & (df["level"] == level) & df["model"].isin(list(models))
    if block is not None:
        m &= df["block"].astype(str) == block
    if variant is not None:
        m &= df["variant"].fillna("") == variant
    r = df[m].dropna(subset=["drop"]).drop_duplicates(["model", "seed"])
    return pd.Series(r["drop"].to_numpy(dtype=float), index=[f"{a}/{int(b)}" for a, b in zip(r["model"], r["seed"])])


# ------------------------------------------------------------------ N16, matched real-label arms at level LM
LM_COLS = [*ST.CONTRAST_COLS, "primary", "label_miou", "sim_label_miou", "sim_label_min", "sim_label_max"]


def n16_design(queue: Path | None = None) -> list[tuple[str, str]]:
    """(dataset, simulated type) of every matched arm, in file order, from the job file of the block
    (fleet/queues/grid_n16.jsonl, from N16_ARMS / N16_FALLBACK). The type is a
    design fact per dataset (coarse, omission on CloudSEN12, coarse and boundary on Kuro Siwo), so it is read, not typed."""
    queue = QUEUE_N16 if queue is None else queue   # read at call time (a test points the module at its own file)
    if not Path(queue).exists():
        return []
    out: list[tuple[str, str]] = []
    for ln in Path(queue).read_text().splitlines():
        if ln.strip():
            j = json.loads(ln)
            key = (str(j["dataset"]), str(j["condition"]))
            if str(j.get("level")) == MATCHED_LEVEL and key not in out:
                out.append(key)
    return out


def primary_type(types: list[str]) -> str:
    """The matched type a dataset is read on when it has two: constants.REAL_MATCHED_TYPE (coarse) where the dataset
    has it, else its only (first) type."""
    return REAL_MATCHED_TYPE if REAL_MATCHED_TYPE in types else (types[0] if types else "")


def achieved_label_miou(calib_dir: Path | None, dataset: str, typ: str) -> tuple[float, float, float]:
    """(mean, min, max) label mIoU of the realisations of the matched arm: configs/noise/calibration_<dataset>_LM.json,
    entries[type].realisations[].miou. NaN without the file."""
    nan = (float("nan"),) * 3
    f = Path(calib_dir) / f"calibration_{dataset}_{MATCHED_LEVEL}.json" if calib_dir is not None else None
    if f is None or not f.exists():
        return nan
    for e in json.loads(f.read_text()).get("entries") or []:
        if str(e.get("type")) == typ and str(e.get("level", MATCHED_LEVEL)) == MATCHED_LEVEL:
            v = [float(r["miou"]) for r in e.get("realisations") or [] if r.get("miou") is not None]
            if v:
                return float(np.mean(v)), float(min(v)), float(max(v))
    return nan


def real_matched_lm(paired: pd.DataFrame, later: pd.DataFrame | None, calib_dir: Path | None = Path("configs/noise"),
                    design: list[tuple[str, str]] | None = None, models: tuple[str, ...] = CORE_MODELS,
                    margin: float = 3.0) -> pd.DataFrame:
    """N16. One row per (real-pair dataset, matched type): d = drop under the real label minus drop of the simulated arm
    at level LM, per (model, seed) unit that has both (stats._contrast_row: paired t with the 95 % interval, TOST at
    ``margin`` with the 90 % interval, MDE). mean_a is the real drop, mean_b the simulated one, ``quantity`` the type,
    ``primary`` marks the type the dataset is counted on. label_miou is the measured label mIoU of the real pair
    (configs/noise/real_<dataset>_<pair>.json), sim_label_* the achieved label mIoU of the arm's five realisations.
    Holm runs over the primary rows of the pair datasets. n = 0 while an arm has not run."""
    design = n16_design() if design is None else design
    rows: list[dict[str, Any]] = []
    for block, ds, _tok, real in PAIR_DATASETS:
        types = [t for d, t in design if d == ds]
        rf = Path(calib_dir) / f"real_{ds}_{real}.json" if calib_dir is not None else None
        q = float(json.loads(rf.read_text())["label_miou"]) if rf is not None and rf.exists() else float("nan")
        ru = RV.real_units(paired, ds, real, models)
        for typ in types:
            su = _units(later, ds, typ, MATCHED_LEVEL, models, block=N16)
            r = ST._contrast_row(ru, su, margin, dataset=ds, contrast="real - matched LM", model="all", quantity=typ)
            mean, lo, hi = achieved_label_miou(calib_dir, ds, typ)
            r.update(note=f"{N16}, real arm {block}", primary=typ == primary_type(types), label_miou=q, sim_label_miou=mean,
                     sim_label_min=lo, sim_label_max=hi)
            rows.append(r)
    fam = [r for r in rows if r["primary"] and r["n"] >= 2]
    for r, ph in zip(fam, ST.holm([r["p_raw"] for r in fam], m=len(PAIR_DATASETS))):
        r["p_holm"] = ph
    return pd.DataFrame(rows).reindex(columns=LM_COLS)


# ------------------------------------------------------------------ N17, hardware replicates
HWR_QUANTITIES = ("clean test mIoU", "noisy test mIoU", "paired drop")
HWR_CONTRAST = "N6 contrast"
HWR_COLS = ["scope", "quantity", "n", "signed", "signed_lo", "signed_hi", "abs", "abs_lo", "abs_hi", "max_abs",
            "rep_est", "rep_lo", "rep_hi", "rep_tost_lo", "rep_tost_hi", "orig_est", "orig_lo", "orig_hi", "orig_tost_lo",
            "orig_tost_hi", "seeds", "rep_class", "orig_class", "n_runs", "n_planned"]
N6_ARMS = ("dinov3_sat", "dinov3_lvd")


def load_originals(path: Path | dict[str, Any] | None = None) -> dict[str, str]:
    """{replicate job id: run id of the original run} from the sidecar the generator writes next to the job file."""
    path = ORIGINALS_N17 if path is None else path
    d = path if isinstance(path, dict) else (json.loads(Path(path).read_text()) if Path(path).exists() else {})
    return {str(k): str(v["run_id"] if isinstance(v, dict) else v) for k, v in d.items()}


def replicate_pairs(manifest: pd.DataFrame | None, originals: dict[str, str]) -> pd.DataFrame:
    """One row per finished replicate whose original is finished too: model, dataset, condition, seed, test mIoU of the
    replicate and of the original in points, and the GPU class of each. Replicates are the manifest rows of block N17,
    the original of each is the run the sidecar names for its job id, checked to be the same model, dataset, condition
    and seed. A replicate without a finished original, or an original of another cell, is left out."""
    cols = ["model", "dataset", "condition", "seed", "rep", "orig", "rep_class", "orig_class"]
    if manifest is None or not len(manifest) or not originals or "job_id" not in manifest.columns:
        return pd.DataFrame(columns=cols)
    m = manifest.copy()
    m["miou_"] = pd.to_numeric(m["test_miou"], errors="coerce")
    m = m[(m["done"].astype(str).str.lower() == "true") & m["miou_"].notna()]
    rep = m[m["block"].astype(str) == HARDWARE_REPLICATE_BLOCK]
    org = m[m["block"].astype(str) != HARDWARE_REPLICATE_BLOCK].drop_duplicates("run_id").set_index("run_id")
    rows = []
    for r in rep.itertuples():
        rid = originals.get(str(r.job_id))
        if rid is None or rid not in org.index:
            continue
        o = org.loc[rid]
        if any(str(getattr(r, k)) != str(o[k]) for k in ("model", "dataset", "condition", "seed")):
            continue
        rows.append(dict(model=r.model, dataset=r.dataset, condition=r.condition, seed=int(r.seed), rep=100.0 * float(r.miou_),
                         orig=100.0 * float(o["miou_"]), rep_class=gpu_short(r.gpu_name), orig_class=gpu_short(o["gpu_name"])))
    return pd.DataFrame(rows, columns=cols).drop_duplicates(["model", "dataset", "condition", "seed"])


def _term_row(scope: str, quantity: str, d: np.ndarray) -> dict[str, Any]:
    """Mean signed and mean absolute difference (replicate minus original) with their 95 % t intervals, and the largest."""
    d = np.asarray(d, dtype=float)
    if not len(d):
        return dict(scope=scope, quantity=quantity, n=0)
    s, slo, shi = ST.t_ci(d)
    a, alo, ahi = ST.t_ci(np.abs(d))
    return dict(scope=scope, quantity=quantity, n=int(len(d)), signed=s, signed_lo=slo, signed_hi=shi, abs=a, abs_lo=alo,
                abs_hi=ahi, max_abs=float(np.abs(d).max()))


def _class_drops(p: pd.DataFrame, col: str) -> pd.DataFrame:
    """Paired drop (clean minus noisy, points) per (model, dataset, condition, seed) inside one class (``col``)."""
    clean = p[p["condition"] == "clean"].set_index(["model", "dataset", "seed"])[col]
    noisy = p[p["condition"] != "clean"]
    keys = list(zip(noisy["model"], noisy["dataset"], noisy["seed"]))
    out = noisy[["model", "dataset", "condition", "seed"]].copy()
    out["drop"] = [float(clean[k]) - float(v) if k in clean.index else float("nan") for k, v in zip(keys, noisy[col])]
    return out.dropna(subset=["drop"])


def _contrast_per_seed(drops: pd.DataFrame, dataset: str) -> pd.Series:
    """C = mean over the four types of (drop of DINOv3-SAT minus drop of DINOv3-LVD) per seed, seeds with all eight."""
    d = drops[(drops["dataset"] == dataset) & drops["condition"].isin(list(NOISE_TYPES)) & drops["model"].isin(list(N6_ARMS))]
    if not len(d):
        return pd.Series(dtype=float)
    w = d.pivot_table(index="seed", columns=["model", "condition"], values="drop", aggfunc="first")
    want = [(m, t) for m in N6_ARMS for t in NOISE_TYPES]
    w = w.reindex(columns=pd.MultiIndex.from_tuples(want)).dropna()
    return (w[N6_ARMS[0]].mean(axis=1) - w[N6_ARMS[1]].mean(axis=1)).astype(float)


def hardware_replicates(manifest: pd.DataFrame | None, originals: Path | dict[str, Any] | None = None,
                        datasets: tuple[str, ...] = DATASETS, margin: float = 3.0) -> pd.DataFrame:
    """N17. Per dataset and pooled over the datasets (scope 'all'), replicate minus original of the same model, dataset,
    condition and seed, in points:
      'clean test mIoU'   over (model, seed), 'noisy test mIoU' over (model, type, seed),
      'paired drop'       drop on the replicate class minus drop on the original class, each drop taken inside one
                          class, over (model, type, seed).
    Each with the mean signed difference, the mean absolute difference, their 95 % t intervals, the largest absolute
    difference and n. And per dataset 'N6 contrast': C on the replicates and on the originals of the same seeds (mean, 95 %
    and 90 % intervals: rep_*, orig_*), the mean of C_replicate minus C_original (``signed``) and its largest absolute
    value. ``n_runs`` of ``n_planned`` replicates are finished (the sidecar lists the planned ones). The differences bound
    the class term from above (GPU class, driver, torch build, harness commit and rerun noise change at once)."""
    orig = load_originals(originals)
    p = replicate_pairs(manifest, orig)
    # planned replicates per dataset: the dataset of each original the sidecar names (the originals are finished runs)
    planned_of: dict[str, int] = {}
    if manifest is not None and len(manifest) and orig:
        ds_of = dict(zip(manifest["run_id"].astype(str), manifest["dataset"].astype(str)))
        for rid in orig.values():
            if rid in ds_of:
                planned_of[ds_of[rid]] = planned_of.get(ds_of[rid], 0) + 1
    drops_r, drops_o = _class_drops(p, "rep"), _class_drops(p, "orig")
    dd = drops_r.merge(drops_o, on=["model", "dataset", "condition", "seed"], suffixes=("_r", "_o")) if len(drops_r) else \
        pd.DataFrame(columns=["dataset", "drop_r", "drop_o"])
    rows: list[dict[str, Any]] = []
    for scope in (*datasets, "all"):
        ps = p if scope == "all" else p[p["dataset"] == scope]
        ds_ = dd if scope == "all" else dd[dd["dataset"] == scope]
        cl, no = ps[ps["condition"] == "clean"], ps[ps["condition"] != "clean"]
        meta = dict(rep_class=" / ".join(sorted(set(ps["rep_class"]))), orig_class=" / ".join(sorted(set(ps["orig_class"]))),
                    n_runs=int(len(ps)))
        planned = len(orig) if scope == "all" else planned_of.get(scope, 0)
        for quantity, d in ((HWR_QUANTITIES[0], (cl["rep"] - cl["orig"]).to_numpy(dtype=float)),
                            (HWR_QUANTITIES[1], (no["rep"] - no["orig"]).to_numpy(dtype=float)),
                            (HWR_QUANTITIES[2], (ds_["drop_r"] - ds_["drop_o"]).to_numpy(dtype=float))):
            rows.append(dict(_term_row(scope, quantity, d), **meta, n_planned=planned))
        if scope == "all":
            continue
        cr, co = _contrast_per_seed(drops_r, scope), _contrast_per_seed(drops_o, scope)
        cr, co = ST._common(cr, co) if len(cr) and len(co) else (cr.iloc[0:0], co.iloc[0:0])
        row: dict[str, Any] = dict(scope=scope, quantity=HWR_CONTRAST, n=int(len(cr)), **meta, n_planned=planned,
                                   seeds=",".join(str(int(s)) for s in cr.index))
        if len(cr):
            for tag, c in (("rep", cr), ("orig", co)):
                est, lo, hi = ST.t_ci(c.to_numpy())
                to = ST.tost_paired(c.to_numpy(), margin)
                row.update({f"{tag}_est": est, f"{tag}_lo": lo, f"{tag}_hi": hi, f"{tag}_tost_lo": to["ci_lo"], f"{tag}_tost_hi": to["ci_hi"]})
            d = (cr - co).to_numpy(dtype=float)
            row.update({k: v for k, v in _term_row(scope, HWR_CONTRAST, d).items() if k not in ("scope", "quantity", "n")})
        rows.append(row)
    out = pd.DataFrame(rows).reindex(columns=HWR_COLS)
    out["n"] = out["n"].fillna(0).astype(int)
    return out


# ------------------------------------------------------------------ N18, one-sided operator variants
VARIANT_SET = tuple(next((v for v, base in VARIANT_TYPES.items() if base == t), t) for t in NOISE_TYPES)   # variants in place
VARIANT_LABEL = {"shift_fixed": "fixed shift", "boundary_dilate": "boundary dilation"}   # display names
VARIANT_GROUPS = (("all", CORE_MODELS), ("gfm", GFMS_F2))
VAR_COLS = ST.CONTRAST_COLS


def type_label(t: str) -> str:
    return VARIANT_LABEL.get(t, t)


def operator_variants(paired: pd.DataFrame, later: pd.DataFrame | None, models: tuple[str, ...] = CORE_MODELS,
                      datasets: tuple[str, ...] = DATASETS, margin: float = 3.0, planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """N18, per core dataset, level L2, main arm (variant ''), seeds 1..``planned``:
      '<variant> - <parent>'      drop under the one-sided variant minus drop under its zero-mean parent per (model, seed)
                                  (mean_a variant, mean_b parent), paired t, TOST at ``margin``, MDE
      'variant ranking <type>'    mean drop of each type of the set {shift_fixed, coarse, boundary_dilate, omission} over
                                  the units that have all six cells, est = mean drop, mean_a = rank (1 = largest drop)
      'base ranking <type>'       the same units under the four original types
    The ranking rows come once over the five core models (model 'all') and once over the two geospatial foundation models
    of F2 (model 'gfm'). n = 0 while a cell has not run."""
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        base = {t: _planned_units(_units(paired, ds, t, "L2", models, variant=""), planned) for t in NOISE_TYPES}
        var = {v: _units(later, ds, v, "L2", models, block=N18, variant="") for v in VARIANT_TYPES}
        for v, parent in VARIANT_TYPES.items():
            rows.append(dict(ST._contrast_row(var[v], base[parent], margin, dataset=ds, contrast=f"{v} - {parent}", model="all",
                                              quantity="drop"), note=N18))
        cells = {**base, **var}
        for group, gm in VARIANT_GROUPS:
            keep = [u for u in sorted(set.intersection(*[set(s.index) for s in cells.values()])) if u.split("/")[0] in gm] \
                if all(len(s) for s in cells.values()) else []
            for name, types in (("variant", VARIANT_SET), ("base", NOISE_TYPES)):
                means = pd.Series({t: float(cells[t].loc[keep].mean()) if keep else float("nan") for t in types})
                ranks = means.rank(ascending=False, method="first")
                for t in types:
                    rows.append(dict(dataset=ds, contrast=f"{name} ranking {t}", model=group, quantity="drop", n=len(keep),
                                     est=means[t], mean_a=float(ranks[t]) if keep else float("nan"), note=f"{N18}, rank in mean_a"))
    return pd.DataFrame(rows).reindex(columns=VAR_COLS)


def _planned_units(s: pd.Series, planned: int) -> pd.Series:
    """Units 'model/seed' of seeds 1..``planned`` (the parents have seeds 6 to 8 on HLS Burn Scars, N18 runs 1 to 5)."""
    return s[[int(str(i).rsplit("/", 1)[1]) <= planned for i in s.index]] if len(s) else s


# ------------------------------------------------------------------ all tables
TABLE_FILES = {"real_matched_lm": "stats_real_matched_lm", "hardware_replicates": "stats_hardware_replicates",
               "operator_variants": "stats_operator_variants"}


def run_all(paired: pd.DataFrame, later: pd.DataFrame | None, manifest: Path | None,
            calib_dir: Path | None = Path("configs/noise"), queue: Path | None = None,
            originals: Path | dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    """The three tables from the main paired runs, the later-block paired runs (paired_later.csv) and the run manifest."""
    man = pd.read_csv(manifest, low_memory=False, keep_default_na=False, na_values=[""]) \
        if manifest is not None and Path(manifest).exists() else None
    return {"real_matched_lm": real_matched_lm(paired, later, calib_dir, n16_design(queue)),
            "hardware_replicates": hardware_replicates(man, originals),
            "operator_variants": operator_variants(paired, later)}


def read_later(tables: Path) -> pd.DataFrame | None:
    """paired_later.csv of a tables directory (aggregate.main), or None where it was not written."""
    f = Path(tables) / "paired_later.csv"
    if not f.exists():
        return None
    try:
        r = pd.read_csv(f, keep_default_na=False, na_values=[""], low_memory=False)
    except pd.errors.EmptyDataError:
        return None
    if "variant" in r.columns:
        r["variant"] = r["variant"].fillna("")
    return r
