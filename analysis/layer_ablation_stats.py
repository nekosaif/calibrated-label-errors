"""Statistics of block N20: the layer ablation. The DINOv3 pair (constants.N20_MODELS)
on the two core datasets at clean, shift L2 and the dataset's worst L2 type, with 0, 6, 12 or 24 trainable transformer
blocks (arms t00 / t06 / t12 / t24, constants.N20_ARMS), every run with the per-layer diagnostics of
metrics.json["layer_diag"]. One function per table, ``run_all`` for ``analysis.stats run``.

  load_layer_diag  the layer_diag block of every ANALYSED N20 run of MANIFEST.csv (the run selection of
                   aggregate.load_runs: a run the pipeline excludes is never opened)
  depth            paired drop and clean mIoU at 0, 6, 12 and 24 trainable blocks, the contrasts between neighbouring
                   depths by seed and DINOv3-SAT minus DINOv3-LVD at every depth        -> stats_n20_depth.csv
  layers, blocks   drift and 1 - CKA per block under noisy against clean labels, summarised by thirds of the trainable
                   blocks, with the selected epoch and drift per epoch as the control
                                                              -> stats_n20_layers.csv, stats_n20_blocks.csv
  region           error rate in the boundary band and in the interior, the increase from clean to noisy labels in
                   each, band minus interior, and the share of the added wrong pixels in the band against
                   band_fraction                                                         -> stats_n20_region.csv
  repro            the t24 minus existing-run difference (and t00 minus the existing frozen run), the
                   reproducibility check                                                  -> stats_n20_repro.csv
  design           arms, trainable blocks and parameters, planned jobs                   -> stats_n20_design.csv
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import stats as ST
from .constants import (DATASET_SHORT, MODEL_SHORT, N20_ARMS, N20_BLOCK, N20_DATASETS, N20_DEPTH, N20_METRICS_KEY, N20_MODELS,
                        PLANNED_SEEDS, RATE_VARIANT, is_layer_ablation_variant, n20_cells)

N20 = N20_BLOCK
ARMS = tuple(sorted(N20_ARMS, key=lambda a: N20_ARMS[a]))            # t00, t06, t12, t24
ARM_OF_DEPTH = {N20_ARMS[a]: a for a in ARMS}
DEPTHS = tuple(sorted(ARM_OF_DEPTH))                                # 0, 6, 12, 24
FULL = ARM_OF_DEPTH[N20_DEPTH]                                       # t24
PARTIAL_ARMS = tuple(a for a in ARMS if 0 < N20_ARMS[a])             # arms with trainable blocks (diagnostics that move)
ROLES = ("shift", "worst")                                           # the two noisy conditions of a dataset
STEPS = ((24, 12), (12, 6), (6, 0))                                  # contrasts between neighbouring depths
THIRDS = ("early", "middle", "late")
PAIR = (N20_MODELS[0], N20_MODELS[1])                                # DINOv3-SAT minus DINOv3-LVD
PAIR_NAME = "-".join(PAIR)


def arm_of(variant: Any) -> str:
    """Arm tag of an N20 variant (pairing_audit.n20_arm: read from frozen_encoder / freeze_blocks, whatever the lr_mult
    part says), '' for a variant without the layer-ablation keys or with a depth outside constants.N20_ARMS."""
    from .pairing_audit import n20_arm

    v = "" if variant is None or (isinstance(variant, float) and np.isnan(variant)) else str(variant)
    if not is_layer_ablation_variant(v):
        return ""
    arm = n20_arm(v)
    return arm if arm in N20_ARMS else ""
CKA_TOL = 1e-6                                                       # a frozen layer has CKA 1 up to float32 rounding


def load_cells() -> dict:
    """configs/later/n20_cells.json (a function so a test can point the module at its own cells)."""
    return n20_cells()


def conditions(cells: dict | None) -> dict[str, dict[str, tuple[str, str]]]:
    """{dataset: {role: (condition, level)}} for the roles 'shift' and 'worst', from the cell file's ``conditions``
    (clean, shift, the worst type, in that order). {} for a dataset the file does not list."""
    out: dict[str, dict[str, tuple[str, str]]] = {}
    for ds, cl in ((cells or {}).get("conditions") or {}).items():
        noisy = [(str(c), str(lv)) for c, lv in cl if str(c) != "clean"]
        shift = next((x for x in noisy if x[0] == "shift"), None)
        worst = next((x for x in noisy if x[0] != "shift"), None)
        out[str(ds)] = {k: v for k, v in (("shift", shift), ("worst", worst)) if v is not None}
    return out


def n20_rows(later: pd.DataFrame | None) -> pd.DataFrame:
    """The N20 rows of paired_later.csv with their arm tag (empty frame without the file or the block)."""
    cols = ["run_id", "model", "dataset", "condition", "level", "seed", "variant", "miou", "clean_miou", "drop", "block", "arm"]
    if later is None or not len(later) or "block" not in later.columns:
        return pd.DataFrame(columns=cols)
    r = later[later["block"].astype(str) == N20].copy()
    r["variant"] = r["variant"].fillna("").astype(str) if "variant" in r.columns else ""
    r["arm"] = [arm_of(v) for v in r["variant"]]
    return r[(r["arm"] != "") & r["model"].isin(N20_MODELS)]


def _jobs(cells: dict | None) -> list[dict[str, Any]]:
    return list((cells or {}).get("jobs") or [])


def existing_runs(paired: pd.DataFrame | None, cells: dict | None, which: str = "all_trainable") -> pd.DataFrame:
    """The existing runs the cell file pairs N20 with (``which`` = 'all_trainable' or 'frozen'), one row per (model,
    dataset, condition, level, seed), read from paired.csv by run id. Without a cell file (no ``jobs``) the all-trainable
    runs are the x1/3 arm of the model (constants.RATE_VARIANT['Third']) at seeds 1 to PLANNED_SEEDS."""
    cols = ["run_id", "model", "dataset", "condition", "level", "seed", "miou", "clean_miou", "drop"]
    if paired is None or not len(paired):
        return pd.DataFrame(columns=cols)
    jobs = _jobs(cells)
    if jobs:
        ids = {str(j[which]["run_id"]) for j in jobs if j.get(which)}
        p = paired[paired["run_id"].astype(str).isin(ids)]
    elif which == "all_trainable":
        v = paired["variant"].fillna("").astype(str)
        want = pd.Series([RATE_VARIANT["Third"].get(m) for m in paired["model"]], index=paired.index)
        p = paired[paired["model"].isin(N20_MODELS) & paired["dataset"].isin(N20_DATASETS) & (v == want)
                   & (paired["seed"].astype(int) <= PLANNED_SEEDS)]
    else:
        p = paired.iloc[0:0]
    return p.drop_duplicates(["model", "dataset", "condition", "level", "seed"])[cols].reset_index(drop=True)


# ------------------------------------------------------------------ loader of metrics.json["layer_diag"]
DIAG_COLS = ["run_id", "model", "dataset", "condition", "level", "seed", "arm", "best_epoch", "groups", "drift", "trainable",
             "encoder_drift", "n_params", "layers", "cka", "band_err", "band_n", "int_err", "int_n", "band_miou", "int_miou",
             "band_fraction", "d_px", "n_trainable_params", "n_encoder_params"]


def _truthy(x: Any) -> bool:
    return bool(x) if isinstance(x, (bool, np.bool_)) else str(x).strip().lower() in ("true", "1")


def _region(d: dict[str, Any]) -> tuple[int, int, float]:
    """(wrong pixels, pixels, mIoU) of a region from its confusion matrix (rows the clean test label)."""
    cm = np.asarray(d["confusion_matrix"], dtype=np.int64)
    return int(cm.sum() - np.trace(cm)), int(cm.sum()), float(d.get("miou", float("nan")))


def load_layer_diag(manifest: pd.DataFrame | Path | None, results: Path | None = None) -> pd.DataFrame:
    """One row per analysed N20 run with its layer_diag block (DIAG_COLS; lists as numpy arrays).

    ``manifest`` is MANIFEST.csv (path or frame) as aggregate.main wrote it, and the selection is its ``analysis``
    column: a run that load_runs excluded (no DONE file, a superseded duplicate, an excluded block) is never opened.
    ``results`` is the run directory root (default: the directory of the manifest). A selected run without the block,
    with another diagnostics version or with wrong shapes is skipped and named in ``frame.attrs['warnings']``:"""
    out = pd.DataFrame(columns=DIAG_COLS)
    out.attrs["warnings"] = []
    if manifest is None:
        return out
    if not isinstance(manifest, pd.DataFrame):
        if not Path(manifest).exists():
            return out
        results = Path(manifest).parent if results is None else results
        manifest = pd.read_csv(manifest, low_memory=False, keep_default_na=False, na_values=[""])
    if results is None or not len(manifest) or not {"block", "analysis", "run_id"} <= set(manifest.columns):
        return out
    sel = manifest[(manifest["block"].astype(str) == N20) & manifest["analysis"].map(_truthy)]
    rows, warns = [], []
    for r in sel.itertuples():
        arm = arm_of(r.variant)
        f = Path(results) / str(r.run_id) / "metrics.json"
        try:
            met = json.loads(f.read_text())
            ld = met[N20_METRICS_KEY]
            drift, cka, reg = ld["drift"], ld["cka"], ld["region"]
            if not arm or int(ld.get("version", 0)) != 1:
                raise ValueError(f"arm {arm!r}, diagnostics version {ld.get('version')}")
            groups, layers = [str(g) for g in drift["groups"]], [str(x) for x in cka["layers"]]
            rel, lin = np.asarray(drift["rel"], dtype=float), np.asarray(cka["linear_cka"], dtype=float)
            train = np.asarray(drift["trainable"], dtype=bool)
            if not (len(groups) == len(rel) == len(train) == N20_DEPTH + 2 and len(layers) == len(lin) == N20_DEPTH + 1):
                raise ValueError(f"{len(groups)} drift groups and {len(layers)} CKA layers")
            be, bn, bm = _region(reg["band"])
            ie, inn, im = _region(reg["interior"])
            enc = ld.get("encoder") or {}
            rows.append(dict(run_id=str(r.run_id), model=str(r.model), dataset=str(r.dataset), condition=str(r.condition),
                             level=str(r.level), seed=int(r.seed), arm=arm, best_epoch=float(met.get("best_epoch", "nan")),
                             groups=groups, drift=rel, trainable=train, encoder_drift=float(drift.get("encoder_rel", "nan")),
                             n_params=np.asarray(drift.get("n_params", []), dtype=np.int64), layers=layers, cka=lin,
                             band_err=be, band_n=bn, int_err=ie, int_n=inn, band_miou=bm, int_miou=im,
                             band_fraction=float(reg.get("band_fraction", "nan")), d_px=int(reg.get("d_px", 0)),
                             n_trainable_params=int(enc.get("n_trainable_encoder_params", -1)),
                             n_encoder_params=int(enc.get("n_encoder_params", -1))))
        except (OSError, KeyError, TypeError, ValueError) as e:
            warns.append(f"{r.run_id}: no usable {N20_METRICS_KEY} block ({type(e).__name__}: {e})")
    out = pd.DataFrame(rows, columns=DIAG_COLS)
    out.attrs["warnings"] = warns
    return out


# ------------------------------------------------------------------ shared row helpers
def _stat(d: Any) -> dict[str, Any]:
    """n, mean, 95 % t interval and two-sided p of per-seed values (stats.paired_t)."""
    a = np.asarray(d, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0)
    t = ST.paired_t(a)
    return dict(n=int(t["n"]), est=float(t["mean"]), ci_lo=t["ci_lo"], ci_hi=t["ci_hi"], p_raw=t["p"])


def _seeds(idx: Any) -> str:
    return ",".join(str(int(s)) for s in sorted(idx))


def _diff(a: pd.Series, b: pd.Series) -> pd.Series:
    """a - b over the common seeds."""
    common = a.index.intersection(b.index)
    return (a.loc[common] - b.loc[common]).sort_index()


# ------------------------------------------------------------------ drop against the number of trainable blocks
DEPTH_COLS = ["kind", "model", "dataset", "role", "condition", "level", "contrast", "n", "est", "ci_lo", "ci_hi", "p_raw",
              "clean", "noisy", "seeds", "source"]


def depth_points(paired: pd.DataFrame | None, later: pd.DataFrame | None, cells: dict | None,
                 planned: int = PLANNED_SEEDS) -> dict[tuple[str, str, str, int], pd.DataFrame]:
    """{(model, dataset, role, depth): frame indexed by seed with drop, clean, noisy (points)} at seeds 1..``planned``.
    Depth 0, 6 and 12 are the N20 arms (paired within the arm by aggregate.paired_table), depth 24 the existing
    all-trainable runs (``existing_runs``). The N20 t24 runs are never a performance point."""
    rev, old = n20_rows(later), existing_runs(paired, cells)
    out: dict[tuple[str, str, str, int], pd.DataFrame] = {}
    for ds, roles in conditions(cells).items():
        for role, (cond, lv) in roles.items():
            for m in N20_MODELS:
                for depth in DEPTHS:
                    src = old if depth == N20_DEPTH else rev[rev["arm"] == ARM_OF_DEPTH[depth]]
                    g = src[(src["model"] == m) & (src["dataset"] == ds) & (src["condition"] == cond) & (src["level"] == lv)]
                    g = g.dropna(subset=["drop", "miou", "clean_miou"])
                    g = g[g["seed"].astype(int) <= planned].drop_duplicates("seed")
                    out[(m, ds, role, depth)] = pd.DataFrame(
                        {"drop": g["drop"].to_numpy(dtype=float), "clean": 100.0 * g["clean_miou"].to_numpy(dtype=float),
                         "noisy": 100.0 * g["miou"].to_numpy(dtype=float)}, index=g["seed"].astype(int).to_numpy()).sort_index()
    return out


def depth(paired: pd.DataFrame | None, later: pd.DataFrame | None, cells: dict | None = None,
          planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """Per (model, dataset, role), rows of four kinds, all in mIoU points and by seed:
      point   contrast 'd00' / 'd06' / 'd12' / 'd24': est = mean paired drop (clean minus noisy, same arm and seed) with
              its 95 % t interval, clean and noisy = the mean clean and noisy test mIoU of the same seeds
      step    contrast '24-12' / '12-6' / '6-0': drop at the deeper arm minus drop at the shallower one over the common
              seeds, paired t interval. The 6, 12 and 24 points share one recipe, the 0 point is the frozen recipe.
      pair    model 'dinov3_sat-dinov3_lvd', contrast 'd<depth>': SAT drop minus LVD drop at that depth by seed
      growth  model 'dinov3_sat-dinov3_lvd', contrast '24-0' / '24-6': the pair difference at 24 blocks minus the pair
              difference at 0 (or 6) blocks by seed, the test of whether the difference grows with depth
    A cell without a run has n = 0 and NaN values."""
    cells = load_cells() if cells is None else cells
    pts = depth_points(paired, later, cells, planned)
    rows: list[dict[str, Any]] = []
    for ds, roles in conditions(cells).items():
        for role, (cond, lv) in roles.items():
            base = dict(dataset=ds, role=role, condition=cond, level=lv)
            for m in N20_MODELS:
                for d in DEPTHS:
                    g = pts[(m, ds, role, d)]
                    rows.append(dict(base, kind="point", model=m, contrast=f"d{d:02d}", **_stat(g["drop"]),
                                     clean=float(g["clean"].mean()) if len(g) else np.nan,
                                     noisy=float(g["noisy"].mean()) if len(g) else np.nan, seeds=_seeds(g.index),
                                     source="existing" if d == N20_DEPTH else f"{N20} {ARM_OF_DEPTH[d]}"))
                for a, b in STEPS:
                    x = _diff(pts[(m, ds, role, a)]["drop"], pts[(m, ds, role, b)]["drop"])
                    rows.append(dict(base, kind="step", model=m, contrast=f"{a}-{b}", **_stat(x), seeds=_seeds(x.index), source=N20))
            pair = {d: _diff(pts[(PAIR[0], ds, role, d)]["drop"], pts[(PAIR[1], ds, role, d)]["drop"]) for d in DEPTHS}
            for d in DEPTHS:
                rows.append(dict(base, kind="pair", model=PAIR_NAME, contrast=f"d{d:02d}", **_stat(pair[d]),
                                 seeds=_seeds(pair[d].index), source="existing" if d == N20_DEPTH else f"{N20} {ARM_OF_DEPTH[d]}"))
            for b in (0, 6):
                x = _diff(pair[N20_DEPTH], pair[b])
                rows.append(dict(base, kind="growth", model=PAIR_NAME, contrast=f"{N20_DEPTH}-{b}", **_stat(x),
                                 seeds=_seeds(x.index), source=N20))
    out = pd.DataFrame(rows).reindex(columns=DEPTH_COLS)
    out["n"] = out["n"].fillna(0).astype(int)
    return out


# ------------------------------------------------------------------ drift and CKA per block
BLOCK_COLS = ["model", "dataset", "arm", "role", "condition", "group", "index", "trainable", "n", "drift", "drift_lo", "drift_hi",
              "cka_dist", "cka_dist_lo", "cka_dist_hi", "seeds"]
LAYER_COLS = ["kind", "model", "dataset", "arm", "role", "condition", "third", "blocks", "quantity", "n", "est", "ci_lo", "ci_hi",
              "p_raw", "largest", "seeds"]


def group_index(group: str) -> int:
    """Block index of a drift group or CKA layer: 0..23 for block_NN, -1 for patch_embed, -2 for the tokens."""
    g = str(group)
    return int(g.split("_")[1]) if g.startswith("block_") else (-1 if g == "patch_embed" else -2)


def thirds(arm: str) -> dict[str, list[int]]:
    """The trainable blocks of an arm (the last N20_ARMS[arm] of the 24) cut into three equal runs, input side first."""
    idx = np.arange(N20_DEPTH - N20_ARMS[arm], N20_DEPTH)
    return {name: [int(i) for i in part] for name, part in zip(THIRDS, np.array_split(idx, 3))}


def _cell(diag: pd.DataFrame, m: str, ds: str, arm: str, cond: str, lv: str) -> pd.DataFrame:
    g = diag[(diag["model"] == m) & (diag["dataset"] == ds) & (diag["arm"] == arm) & (diag["condition"] == cond)
             & (diag["level"] == lv)]
    return g.drop_duplicates("seed").set_index("seed").sort_index()


def _roles(cells: dict | None, ds: str, clean: bool = False) -> list[tuple[str, str, str]]:
    """(role, condition, level) of a dataset: the two noisy roles, after 'clean' when asked."""
    out = [("clean", "clean", "clean")] if clean else []
    return out + [(role, c, lv) for role, (c, lv) in conditions(cells).get(ds, {}).items()]


def _by_block(r: pd.Series) -> tuple[dict[int, float], dict[int, float]]:
    """({block index: drift}, {block index: 1 - CKA}) of one run."""
    drift = {group_index(g): float(v) for g, v in zip(r["groups"], r["drift"])}
    dist = {group_index(g): 1.0 - float(v) for g, v in zip(r["layers"], r["cka"])}
    return drift, dist


def blocks(diag: pd.DataFrame, cells: dict | None = None) -> pd.DataFrame:
    """the figure's values. Per (model, dataset, arm with trainable blocks, role in clean / shift / worst) and drift
    group (patch_embed, tokens, block_00..block_23): the mean over seeds of the relative drift and of 1 - CKA (NaN for
    the tokens, which have no CKA layer), with the smallest and largest seed (the seed range), and n."""
    cells = load_cells() if cells is None else cells
    rows: list[dict[str, Any]] = []
    for ds in conditions(cells):
        for m in N20_MODELS:
            for arm in PARTIAL_ARMS:
                for role, cond, lv in _roles(cells, ds, clean=True):
                    g = _cell(diag, m, ds, arm, cond, lv)
                    if not len(g):
                        continue
                    groups = list(g.iloc[0]["groups"])
                    dr = np.stack([np.asarray(x, dtype=float) for x in g["drift"]])
                    per = [_by_block(r)[1] for _s, r in g.iterrows()]
                    for k, name in enumerate(groups):
                        i = group_index(name)
                        cd = np.array([p.get(i, np.nan) for p in per], dtype=float)
                        has = bool(np.isfinite(cd).any())
                        rows.append(dict(model=m, dataset=ds, arm=arm, role=role, condition=cond, group=name, index=i,
                                         trainable=bool(g.iloc[0]["trainable"][k]), n=int(len(g)), drift=float(dr[:, k].mean()),
                                         drift_lo=float(dr[:, k].min()), drift_hi=float(dr[:, k].max()),
                                         cka_dist=float(np.nanmean(cd)) if has else np.nan,
                                         cka_dist_lo=float(np.nanmin(cd)) if has else np.nan,
                                         cka_dist_hi=float(np.nanmax(cd)) if has else np.nan, seeds=_seeds(g.index)))
    return pd.DataFrame(rows, columns=BLOCK_COLS)


def frozen_check(diag: pd.DataFrame) -> list[dict[str, Any]]:
    """Per (dataset, arm) over both models and every condition: the largest relative drift of a group that is not
    trainable and the smallest CKA of a layer under the frozen part (patch_embed and the leading blocks that are not
    trainable). Zero and one by construction, reported as the check that a frozen part is frozen. est = the largest
    drift, ci_lo = the smallest CKA, n = runs, largest = True where a run breaks the rule (never expected)."""
    rows = []
    for (ds, arm), g in diag.groupby(["dataset", "arm"], sort=True) if len(diag) else []:
        worst_d, worst_c, n = 0.0, 1.0, 0
        for r in g.itertuples():
            tr = dict(zip((group_index(x) for x in r.groups), r.trainable))
            frozen = [not t for t in r.trainable]
            if not any(frozen):
                continue
            n += 1
            worst_d = max(worst_d, float(np.max(np.asarray(r.drift)[frozen])))
            lead = 0
            while lead < N20_DEPTH and not tr.get(lead, True):
                lead += 1
            under = [v for name, v in zip(r.layers, r.cka) if group_index(name) < lead and not tr.get(-1, True)]
            if under:
                worst_c = min(worst_c, float(np.min(under)))
        if n:
            rows.append(dict(kind="frozen", model="all", dataset=ds, arm=arm, role="all", condition="all", third="frozen",
                             quantity="max_drift_min_cka", n=n, est=worst_d, ci_lo=worst_c,
                             largest=bool(worst_d != 0.0 or worst_c < 1.0 - CKA_TOL)))
    return rows


def layers(diag: pd.DataFrame, cells: dict | None = None) -> pd.DataFrame:
    """Per (model, dataset, arm t06 / t12 / t24, noisy role) and part of the trainable blocks (third 'early',
    'middle', 'late', input side first, and 'all'), by seed against the clean run of the same arm and seed:
      drift_ratio       mean over the part's blocks of drift(noisy) / drift(clean); for 'all' the mean over every
                        trainable block
      cka_diff          mean over the part's blocks of (1 - CKA noisy) - (1 - CKA clean)
      drift_ratio_step  drift_ratio times best_epoch(clean) / best_epoch(noisy): drift per optimiser step, the control
                        for early stopping selecting another epoch under noise (within an arm and dataset the steps per
                        epoch are the same, so the ratio of steps is the ratio of selected epochs)
      epoch_clean, epoch_noisy   mean selected epoch of the paired runs (third 'all' only)
    Each with n, mean and 95 % t interval over seeds. ``largest`` marks, among the three thirds of a cell, the third
    whose drift ratio is furthest from one (on the log scale) and the third whose CKA difference is largest in absolute
    value. Plus the 'frozen' rows of ``frozen_check``. Five seeds for t06 and t12, three for t24."""
    cells = load_cells() if cells is None else cells
    rows: list[dict[str, Any]] = []
    for ds in conditions(cells):
        for m in N20_MODELS:
            for arm in PARTIAL_ARMS:
                parts = {**thirds(arm), "all": [i for v in thirds(arm).values() for i in v]}
                clean = _cell(diag, m, ds, arm, "clean", "clean")
                for role, cond, lv in _roles(cells, ds):
                    noisy = _cell(diag, m, ds, arm, cond, lv)
                    seeds = sorted(set(clean.index) & set(noisy.index))
                    vals: dict[tuple[str, str], list[float]] = {}
                    for s in seeds:
                        (dc, cc), (dn, cn) = _by_block(clean.loc[s]), _by_block(noisy.loc[s])
                        step = float(clean.loc[s, "best_epoch"]) / float(noisy.loc[s, "best_epoch"]) \
                            if float(noisy.loc[s, "best_epoch"]) > 0 else np.nan
                        for part, idx in parts.items():
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = float(np.mean([dn[i] / dc[i] if dc[i] > 0 else np.nan for i in idx]))
                            vals.setdefault((part, "drift_ratio"), []).append(ratio)
                            vals.setdefault((part, "cka_diff"), []).append(float(np.mean([cn[i] - cc[i] for i in idx])))
                            vals.setdefault((part, "drift_ratio_step"), []).append(ratio * step)
                        vals.setdefault(("all", "epoch_clean"), []).append(float(clean.loc[s, "best_epoch"]))
                        vals.setdefault(("all", "epoch_noisy"), []).append(float(noisy.loc[s, "best_epoch"]))
                    cell = []
                    for part, idx in parts.items():
                        for q in ("drift_ratio", "cka_diff", "drift_ratio_step", *(("epoch_clean", "epoch_noisy") if part == "all" else ())):
                            cell.append(dict(kind="part", model=m, dataset=ds, arm=arm, role=role, condition=cond, third=part,
                                             blocks=f"{idx[0]}-{idx[-1]}", quantity=q, **_stat(vals.get((part, q), [])),
                                             largest=False, seeds=_seeds(seeds)))
                    for q, key in (("drift_ratio", lambda r: abs(np.log(r["est"])) if r["est"] > 0 else np.nan),
                                   ("cka_diff", lambda r: abs(r["est"]))):
                        cand = [(key(r), THIRDS.index(r["third"]), r) for r in cell
                                if r["quantity"] == q and r["third"] in THIRDS and r.get("n") and np.isfinite(r.get("est", np.nan))]
                        cand = [c for c in cand if np.isfinite(c[0])]
                        if len(cand) == len(THIRDS):
                            max(cand, key=lambda c: (c[0], -c[1]))[2]["largest"] = True
                    rows += cell
    rows += frozen_check(diag)
    out = pd.DataFrame(rows).reindex(columns=LAYER_COLS)
    out["n"] = out["n"].fillna(0).astype(int)
    return out


# ------------------------------------------------------------------ boundary band against interior
REGION_COLS = ["kind", "model", "dataset", "arm", "role", "condition", "quantity", "n", "est", "ci_lo", "ci_hi", "p_raw", "seeds"]
REGION_QUANTITIES = ("band_clean", "band_noisy", "int_clean", "int_noisy", "d_band", "d_int", "band_minus_int", "share",
                     "share_pooled", "band_fraction", "miou_band_clean", "miou_band_noisy", "miou_int_clean", "miou_int_noisy")


def region_units(diag: pd.DataFrame, m: str, ds: str, arm: str, cond: str, lv: str) -> pd.DataFrame:
    """Per seed with a clean and a noisy run of the cell: error rates in percent (band and interior, clean and noisy),
    their increases d_band and d_int in points, band_minus_int = d_band - d_int, the added wrong pixels in the band and
    in total (add_band, add_all), share = add_band / add_all (NaN unless the noisy run has more wrong pixels than the
    clean one), band_fraction and the regional mIoU in points."""
    clean, noisy = _cell(diag, m, ds, arm, "clean", "clean"), _cell(diag, m, ds, arm, cond, lv)
    rows = []
    for s in sorted(set(clean.index) & set(noisy.index)):
        c, n = clean.loc[s], noisy.loc[s]
        rate = lambda r, k: 100.0 * float(r[f"{k}_err"]) / float(r[f"{k}_n"])   # noqa: E731
        add_band = float(n["band_err"]) - float(c["band_err"])
        add_all = add_band + float(n["int_err"]) - float(c["int_err"])
        d_band, d_int = rate(n, "band") - rate(c, "band"), rate(n, "int") - rate(c, "int")
        rows.append(dict(seed=int(s), band_clean=rate(c, "band"), band_noisy=rate(n, "band"), int_clean=rate(c, "int"),
                         int_noisy=rate(n, "int"), d_band=d_band, d_int=d_int, band_minus_int=d_band - d_int, add_band=add_band,
                         add_all=add_all, share=100.0 * add_band / add_all if add_all > 0 else np.nan,
                         band_fraction=100.0 * float(n["band_fraction"]), miou_band_clean=100.0 * float(c["band_miou"]),
                         miou_band_noisy=100.0 * float(n["band_miou"]), miou_int_clean=100.0 * float(c["int_miou"]),
                         miou_int_noisy=100.0 * float(n["int_miou"])))
    cols = ["seed", *[q for q in REGION_QUANTITIES if q != "share_pooled"], "add_band", "add_all"]
    return pd.DataFrame(rows, columns=cols).set_index("seed")


def region(diag: pd.DataFrame, cells: dict | None = None) -> pd.DataFrame:
    """long format, every value by seed against the clean run of the same arm and seed (errors are against the
    CLEAN test labels in every condition):
      kind 'cell'   per (model, dataset, arm, noisy role) the REGION_QUANTITIES: error rates in percent, their
                    increases d_band and d_int in points with 95 % t intervals, band_minus_int (the paired difference
                    of the two increases), share (percent of the added wrong pixels that lie in the band, mean over
                    the seeds whose noisy run has more wrong pixels), share_pooled (the same ratio of the sums over
                    seeds), band_fraction (percent of valid test pixels in the band, the chance level of the share)
      kind 'dataset' band_fraction over every N20 run of the dataset (mean in est, smallest and largest run in ci_lo and
                    ci_hi): a property of the clean test set, the same for every run
      kind 'type'   role 'shift-worst': share and band_minus_int under shift minus under the worst type by seed, the
                    test of whether the boundary-displacing type sits in the band more than the area type
      kind 'depth'  arm '<a>-t24' for a in t00 / t06 / t12: d_band and d_int of the arm minus those of t24 by seed
                    (does freezing more blocks protect the band, the interior, or neither)"""
    cells = load_cells() if cells is None else cells
    rows: list[dict[str, Any]] = []
    for ds in conditions(cells):
        own = diag[diag["dataset"] == ds] if len(diag) else diag
        bf = 100.0 * own["band_fraction"].to_numpy(dtype=float) if len(own) else np.array([])
        rows.append(dict(kind="dataset", model="all", dataset=ds, arm="all", role="all", condition="all", quantity="band_fraction",
                         n=int(len(bf)), est=float(bf.mean()) if len(bf) else np.nan, ci_lo=float(bf.min()) if len(bf) else np.nan,
                         ci_hi=float(bf.max()) if len(bf) else np.nan))
        for m in N20_MODELS:
            units: dict[tuple[str, str], pd.DataFrame] = {}
            for arm in ARMS:
                for role, cond, lv in _roles(cells, ds):
                    u = units[(arm, role)] = region_units(diag, m, ds, arm, cond, lv)
                    base = dict(kind="cell", model=m, dataset=ds, arm=arm, role=role, condition=cond, seeds=_seeds(u.index))
                    for q in REGION_QUANTITIES:
                        if q == "share_pooled":
                            tot = float(u["add_all"].sum()) if len(u) else 0.0
                            rows.append(dict(base, quantity=q, n=int(len(u)) if tot > 0 else 0,
                                             est=100.0 * float(u["add_band"].sum()) / tot if tot > 0 else np.nan))
                        else:
                            rows.append(dict(base, quantity=q, **_stat(u[q])))
                if all((arm, r) in units for r in ROLES):
                    a, b = units[(arm, "shift")], units[(arm, "worst")]
                    for q in ("share", "band_minus_int"):
                        x = _diff(a[q].dropna(), b[q].dropna())
                        rows.append(dict(kind="type", model=m, dataset=ds, arm=arm, role="shift-worst", condition="", quantity=q,
                                         **_stat(x), seeds=_seeds(x.index)))
            for role, cond, _lv in _roles(cells, ds):
                for arm in ARMS[:-1]:
                    for q in ("d_band", "d_int"):
                        x = _diff(units[(arm, role)][q], units[(FULL, role)][q])
                        rows.append(dict(kind="depth", model=m, dataset=ds, arm=f"{arm}-{FULL}", role=role, condition=cond,
                                         quantity=q, **_stat(x), seeds=_seeds(x.index)))
    out = pd.DataFrame(rows).reindex(columns=REGION_COLS)
    out["n"] = out["n"].fillna(0).astype(int)
    return out


# ------------------------------------------------------------------ reproducibility: N20 replicate minus existing run
REPRO_COLS = ["scope", "arm", "quantity", "n", "signed", "signed_lo", "signed_hi", "abs", "abs_lo", "abs_hi", "max_abs",
              "n_planned"]
REPRO_QUANTITIES = ("test mIoU", "paired drop")
REPRO_ARMS = ((FULL, "all_trainable"), (ARMS[0], "frozen"))


def repro(paired: pd.DataFrame | None, later: pd.DataFrame | None, cells: dict | None = None) -> pd.DataFrame:
    """The N20 runs that repeat an existing cell with the diagnostics on and nothing else changed: t24 against the
    existing all-trainable run and t00 against the existing frozen run of the same model, dataset, condition and seed
    (configs/later/n20_cells.json). Per scope (a dataset, or 'all' = both datasets and both models pooled) and
    quantity (test mIoU of every run, paired drop of the noisy runs, in points): the mean signed difference N20 minus
    existing, the mean absolute difference, both with 95 % t intervals over the pairs, the largest absolute difference,
    n pairs and the planned pairs. Expected within seed noise. Hardware may differ (N20 runs on the H100 lane)."""
    cells = load_cells() if cells is None else cells
    rev = n20_rows(later)
    key = ["model", "dataset", "condition", "level", "seed"]
    rows: list[dict[str, Any]] = []
    for arm, which in REPRO_ARMS:
        old = existing_runs(paired, cells, which) if _jobs(cells) else existing_runs(paired, cells).iloc[0:0]
        new = rev[rev["arm"] == arm].drop_duplicates(key)
        j = new.merge(old, on=key, suffixes=("_new", "_old")) if len(new) and len(old) else pd.DataFrame(
            columns=[*key, "miou_new", "miou_old", "drop_new", "drop_old"])
        planned = pd.DataFrame([dict(dataset=x["dataset"]) for x in _jobs(cells) if x.get("arm") == arm and x.get(which)],
                               columns=["dataset"])
        for scope in (*N20_DATASETS, "all"):
            g = j if scope == "all" else j[j["dataset"] == scope]
            n_planned = int(len(planned) if scope == "all" else (planned["dataset"] == scope).sum())
            for q, d in ((REPRO_QUANTITIES[0], 100.0 * (g["miou_new"].astype(float) - g["miou_old"].astype(float))),
                         (REPRO_QUANTITIES[1], (g["drop_new"].astype(float) - g["drop_old"].astype(float)).dropna())):
                d = np.asarray(d, dtype=float)
                r: dict[str, Any] = dict(scope=scope, arm=arm, quantity=q, n=int(len(d)), n_planned=n_planned)
                if len(d):
                    s, slo, shi = ST.t_ci(d)
                    a, alo, ahi = ST.t_ci(np.abs(d))
                    r.update(signed=s, signed_lo=slo, signed_hi=shi, abs=a, abs_lo=alo, abs_hi=ahi, max_abs=float(np.abs(d).max()))
                rows.append(r)
    return pd.DataFrame(rows).reindex(columns=REPRO_COLS)


# ------------------------------------------------------------------ design facts
DESIGN_COLS = ["arm", "trainable_blocks", "n_trainable_params", "n_encoder_params", "params_source", "n_planned", "seeds",
               "n_diag", "d_px"]


def design(diag: pd.DataFrame, cells: dict | None = None) -> pd.DataFrame:
    """One row per arm: trainable blocks (constants.N20_ARMS), trainable encoder parameters, planned jobs and seeds
    (the cell file) and runs with diagnostics. The parameter count is read from a run of the arm (manifest keys repeated
    in layer_diag.encoder), else derived from any N20 run: blocks times the parameters of one block (drift.n_params), or
    the whole encoder for t24, and 0 for t00. NaN before the first N20 run."""
    cells = load_cells() if cells is None else cells
    jobs = _jobs(cells)
    per_block = enc = np.nan
    d_px = int(diag["d_px"].iloc[0]) if len(diag) else 0
    if len(diag):
        r = diag.iloc[0]
        blk = [int(n) for g, n in zip(r["groups"], r["n_params"]) if group_index(g) >= 0]
        per_block = float(blk[0]) if blk and len(set(blk)) == 1 else np.nan
        enc = float(r["n_encoder_params"]) if int(r["n_encoder_params"]) > 0 else np.nan
    rows = []
    for arm in ARMS:
        k = N20_ARMS[arm]
        own = diag[diag["arm"] == arm] if len(diag) else diag
        own_n = sorted({int(x) for x in own["n_trainable_params"] if int(x) >= 0}) if len(own) else []
        if len(own_n) == 1:
            n, src = float(own_n[0]), "run"
        elif k == 0:
            n, src = (0.0, "definition") if len(diag) else (np.nan, "")
        else:
            n = enc if k == N20_DEPTH else k * per_block
            src = "derived" if np.isfinite(n) else ""
        seeds = sorted({int(j["seed"]) for j in jobs if j.get("arm") == arm}) or list((cells.get("arms") or {}).get(arm, {}).get("seeds", []))
        rows.append(dict(arm=arm, trainable_blocks=k, n_trainable_params=n, n_encoder_params=enc, params_source=src,
                         n_planned=sum(1 for j in jobs if j.get("arm") == arm), seeds=len(seeds), n_diag=int(len(own)), d_px=d_px))
    return pd.DataFrame(rows, columns=DESIGN_COLS)


# ------------------------------------------------------------------
TABLE_FILES = {"n20_depth": "stats_n20_depth", "n20_layers": "stats_n20_layers", "n20_blocks": "stats_n20_blocks",
               "n20_region": "stats_n20_region", "n20_repro": "stats_n20_repro", "n20_design": "stats_n20_design"}
SUMMARY_KEYS = tuple(k for k in TABLE_FILES if k != "n20_blocks")   # the per-block table feeds the figure only


def run_all(paired: pd.DataFrame, later: pd.DataFrame | None, manifest: Path | pd.DataFrame | None,
            cells: dict | None = None, results: Path | None = None) -> dict[str, pd.DataFrame]:
    """The six tables from the paired runs (paired.csv), the later-block paired runs (paired_later.csv) and the
    layer_diag blocks of the analysed N20 runs of the run manifest."""
    cells = load_cells() if cells is None else cells
    diag = load_layer_diag(manifest, results)
    return {"n20_depth": depth(paired, later, cells), "n20_layers": layers(diag, cells), "n20_blocks": blocks(diag, cells),
            "n20_region": region(diag, cells), "n20_repro": repro(paired, later, cells), "n20_design": design(diag, cells)}
