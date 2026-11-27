"""Robustness analyses on the existing runs. Nothing here trains or touches a GPU.

  margin_sensitivity    every equivalence verdict read a second time at a margin scaled to the drop of the two arms
                        (and, for N6 / F1 / F2, on retention)                      -> stats_margin_sensitivity.csv
  hardware_single_class N6 and F2 on the seeds whose runs sit on one GPU class      -> stats_hardware_control.csv
  hardware_duplicates   same configuration and seed run on two GPU classes          -> stats_hardware_duplicates.csv
  real_matched_interp   H7 against the simulated drop interpolated to the label mIoU of the real pair
                                                                                    -> stats_real_interp.csv
  rank_agreement        does the clean-label ranking of the encoders predict the ranking under label errors
                                                                                    -> stats_rank_agreement.csv, stats_rank_points.csv

``analysis.stats run`` calls ``run_all`` and writes the tables.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats as ST
from .constants import HARDWARE_REPLICATE_BLOCK  # noqa: E402
from .constants import (CORE_MODELS, D_REALCOV, DATASET_SHORT, DATASETS, DECODERS, EXT_DATASETS, GFMS_F2, LR_LEVEL,
                        MATCHED_LR, MITIGATION_LOSSES, NOISE_TYPES, PLANNED_SEEDS, REAL_LEVEL, REAL_MATCHED_TYPE,
                        REALCOV_VARIANT, gpu_short)

# ------------------------------------------------------------------ margin sensitivity
# THE RULE (stated once here):
#   scaled margin of a contrast on a dataset = MS_FRACTION x the mean L2 drop of its two arms on that dataset,
#   never above the registered margin (so the second reading can only be the tighter one).
# Where the fraction comes from: the plan registered +-3 points with the two core datasets in view. Three points are
# about one fifth of the mean L2 drop on HLS Burn Scars (15.4 points, the dataset the plan sized the margin on) and
# about two thirds of the drop on FLAIR-2 (4.7 points). A margin of two thirds of the effect tests nothing (one arm
# may lose a third less and the other a third more), one fifth is the share at which the registered margin was meant
# to work. The fraction is therefore fixed at 0.20, a round number set before the scaled verdicts were read, not fitted
# to them. The margin is treated as a fixed number: the sampling error of the mean drop it is scaled by is ignored,
# which is the usual simplification of a relative margin.
# The retention reading (N6, F1, F2) is the same rule on the other scale: the difference of the two retentions in
# points of the clean mIoU, with the margin MS_FRACTION x the mean share lost by the two arms (100 - retention).
MS_FRACTION = 0.20
MS_FAMILIES = ("N6", "F1", "F2")           # the contrasts with a per-dataset verdict on all nine segmentation datasets
MS_STEM = {"N6": "N6-", "F1": "F1-", "F2": "F2-", "H5": "H5-"}
H6_CONTRASTS = (("RQ1 at x1", "H6-RQ1-x1-"), ("RQ1 at x1/3", "H6-RQ1-x1/3-"), ("F2 at x1", "H6-F2-x1-"),
                ("F2 at x1/3", "H6-F2-x1/3-"))
MS_COLS = ["family", "label", "stem", "dataset", "block", "kinds", "n", "est", "ci_lo", "ci_hi", "tost_ci_lo", "tost_ci_hi",
           "mean_a", "mean_b", "mean_drop", "margin", "verdict", "margin_share", "margin_scaled", "verdict_scaled",
           "ret_n", "ret_est", "ret_tost_lo", "ret_tost_hi", "ret_margin", "ret_verdict"]


def _f(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def scaled_margin(mean_a: Any, mean_b: Any, fraction: float = MS_FRACTION, cap: float | None = 3.0) -> float:
    """``fraction`` x the mean of the two arm means (the mean L2 drop of the two arms), at most ``cap``. A negative
    mean (the arms gain under label errors) gives a margin of zero. NaN while an arm has no value."""
    a, b = _f(mean_a), _f(mean_b)
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    m = fraction * max(0.0, (a + b) / 2.0)
    return m if cap is None else min(float(cap), m)


def read_verdict(ci_lo: Any, ci_hi: Any, tost_lo: Any, tost_hi: Any, margin: Any) -> str:
    """Verdict code of a contrast at ``margin`` (the dataset verdict rule): 'equivalent' when the 90 %
    interval lies inside (-margin, margin), else 'undetermined' when the 95 % interval covers zero, else 'more'
    (interval above zero, arm a loses more) or 'less'. '' without an interval."""
    lo, hi, tl, th, m = _f(ci_lo), _f(ci_hi), _f(tost_lo), _f(tost_hi), _f(margin)
    if any(math.isnan(v) for v in (lo, hi, tl, th, m)):
        return ""
    if -m < tl and th < m:
        return "equivalent"
    return "undetermined" if lo <= 0 <= hi else ("more" if lo > 0 else "less")


def _ms_row(family: str, label: str, stem: str, dataset: str, block: str, kinds: str, n: Any, est: Any, ci_lo: Any, ci_hi: Any,
            tost_lo: Any, tost_hi: Any, mean_a: Any, mean_b: Any, margin: float, fraction: float) -> dict[str, Any]:
    n = int(n) if _f(n) == _f(n) else 0
    md = (_f(mean_a) + _f(mean_b)) / 2.0 if n else float("nan")
    ms = scaled_margin(mean_a, mean_b, fraction, margin) if n else float("nan")
    return dict(family=family, label=label, stem=stem, dataset=dataset, block=block, kinds=kinds, n=n,
                est=_f(est) if n else float("nan"), ci_lo=_f(ci_lo), ci_hi=_f(ci_hi), tost_ci_lo=_f(tost_lo), tost_ci_hi=_f(tost_hi),
                mean_a=_f(mean_a), mean_b=_f(mean_b), mean_drop=md, margin=margin,
                verdict=read_verdict(ci_lo, ci_hi, tost_lo, tost_hi, margin) if n >= 2 else "",
                margin_share=100.0 * margin / md if n and md > 0 else float("nan"), margin_scaled=ms,
                verdict_scaled=read_verdict(ci_lo, ci_hi, tost_lo, tost_hi, ms) if n >= 2 else "")


def n6_sat_rows(paired: pd.DataFrame, core: bool) -> pd.DataFrame:
    """The run rows the SAT x1/3 arm of N6 is read from: on a core dataset the N6 arm only (the same variant also names
    N2 probe runs, stats.matched_lr_contrast), on an extension dataset every run."""
    if not core:
        return paired
    arm = paired["arm"].fillna("") if "arm" in paired.columns else pd.Series("", index=paired.index)
    return paired[(arm == "N6 matched lr") | (paired["variant"] != MATCHED_LR["variant"])]


def family_arm_series(paired: pd.DataFrame, family: str, dataset: str, value: str = "drop") -> tuple[pd.Series, pd.Series]:
    """Per-seed arms (a, b) of N6, F1 or F2 on ``dataset`` in ``value`` (drop in points, or retention as a ratio),
    each averaged over the four L2 types, the arms of stats.run_families / matched_lr_contrast / extension_contrasts."""
    core = dataset in DATASETS
    if family == "N6":
        a = ST.type_avg(n6_sat_rows(paired, core), "dinov3_sat", dataset, value, variant=MATCHED_LR["variant"])
        b = ST.type_avg(paired, "dinov3_lvd", dataset, value)
    elif family == "F1":
        a, b = ST.type_avg(paired, "dinov3_sat", dataset, value), ST.type_avg(paired, "dinov3_lvd", dataset, value)
    elif family == "F2":
        g = [ST.type_avg(paired, m, dataset, value) for m in GFMS_F2]
        a = ST._mean_across(g) if all(len(x) for x in g) else pd.Series(dtype=float)
        b = ST.type_avg(paired, "resnet50", dataset, value)
    else:
        raise ValueError(f"unknown family {family}")
    return a, b


def retention_reading(paired: pd.DataFrame, family: str, dataset: str, fraction: float = MS_FRACTION) -> dict[str, Any]:
    """The second reading on retention: retention of arm a minus arm b in points of the clean mIoU (seed paired), its
    90 % interval, the margin ``fraction`` x the mean share the two arms lose (100 - retention) and the verdict."""
    out = dict(ret_n=0, ret_est=float("nan"), ret_tost_lo=float("nan"), ret_tost_hi=float("nan"), ret_margin=float("nan"),
               ret_verdict="")
    try:
        a, b = family_arm_series(paired, family, dataset, "retention")
    except (KeyError, ValueError):
        return out
    if not len(a) or not len(b):
        return out
    a, b = ST._common(a * 100.0, b * 100.0)
    d = (a - b).to_numpy(dtype=float)
    if len(d) < 2:
        return dict(out, ret_n=len(d))
    pt, to = ST.paired_t(d), ST.tost_paired(d, 1.0)
    m = fraction * max(0.0, 100.0 - (float(a.mean()) + float(b.mean())) / 2.0)
    return dict(ret_n=len(d), ret_est=pt["mean"], ret_tost_lo=to["ci_lo"], ret_tost_hi=to["ci_hi"], ret_margin=m,
                ret_verdict=read_verdict(pt["ci_lo"], pt["ci_hi"], to["ci_lo"], to["ci_hi"], m))


def _pick(df: pd.DataFrame | None, **kw: Any) -> pd.Series | None:
    if df is None or not len(df):
        return None
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        if k not in df.columns:
            return None
        m &= df[k].astype(str) == str(v)
    r = df[m]
    return r.iloc[0] if len(r) else None


def margin_sensitivity(paired: pd.DataFrame, fam: pd.DataFrame | None, matched_lr: pd.DataFrame | None,
                       decoder: pd.DataFrame | None, matched_lr_all: pd.DataFrame | None, mitigation: pd.DataFrame | None,
                       extension: pd.DataFrame | None, margin: float = 3.0, fraction: float = MS_FRACTION) -> pd.DataFrame:
    """One row per equivalence verdict with both readings. The estimate and the two intervals are the
    reported ones (stats.csv, stats_matched_lr.csv, stats_decoder.csv, stats_matched_lr_all.csv, stats_mitigation.csv,
    stats_extension.csv), so the verdict at the registered margin is the reported verdict and only the margin changes.
    Rows: N6 / F1 / F2 on the two core datasets and on D1..D7 (with the retention reading), the H5 decoder contrast per
    head on the core datasets and pooled over the heads on D1..D7, the H6 contrasts at a common rate, and the N14 loss
    contrasts. ``block`` and ``kinds`` name what the row rests on (completeness)."""
    rows: list[dict[str, Any]] = []

    def cc(family: str, label: str, stem: str, ds: str, block: str, kinds: str, r: pd.Series | None) -> dict[str, Any]:
        if r is None:
            return _ms_row(family, label, stem, ds, block, kinds, 0, *([float("nan")] * 7), margin, fraction)
        return _ms_row(family, label, stem, ds, block, kinds, r.get("n"), r.get("est"), r.get("ci_lo"), r.get("ci_hi"),
                       r.get("tost_ci_lo"), r.get("tost_ci_hi"), r.get("mean_a"), r.get("mean_b"), margin, fraction)

    for ds in DATASETS:
        tok = DATASET_SHORT[ds]
        r = None
        if matched_lr is not None and len(matched_lr):
            m = matched_lr[(matched_lr["dataset"] == ds) & (matched_lr["quantity"] == "drop")
                           & matched_lr["contrast"].astype(str).str.startswith("SAT x1/3")]
            r = m.iloc[0] if len(m) else None
        rows.append(_ms_row("N6", "N6", f"N6-{tok}", ds, "N6", "", 0, *([float("nan")] * 7), margin, fraction) if r is None else
                    _ms_row("N6", "N6", f"N6-{tok}", ds, "N6", "", r.get("n"), r.get("diff"), r.get("ci_lo"), r.get("ci_hi"),
                            r.get("tost_ci_lo"), r.get("tost_ci_hi"), r.get("mean_a"), r.get("mean_lvd"), margin, fraction))
        for fm in ("F1", "F2"):
            p, t = _pick(fam, family=fm, dataset=ds, test="primary"), _pick(fam, family=fm, dataset=ds, test="TOST")
            rows.append(_ms_row(fm, fm, f"{MS_STEM[fm]}{tok}", ds, "A1", "", 0, *([float("nan")] * 7), margin, fraction)
                        if p is None or t is None else
                        _ms_row(fm, fm, f"{MS_STEM[fm]}{tok}", ds, "A1", "", p.get("n"), p.get("est"), p.get("ci_lo"), p.get("ci_hi"),
                                t.get("ci_lo"), t.get("ci_hi"), p.get("arm_a_mean"), p.get("arm_b_mean"), margin, fraction))
        for _impl, block, suffix, label in DECODERS:
            rows.append(cc("H5", f"H5, {label} head", f"H5-{suffix}-{tok}", ds, block, "",
                           _pick(decoder, dataset=ds, contrast="H5 decoder" if label == "SegFormer" else f"H5 decoder [{label}]",
                                 model="all")))   # the SegFormer contrast keeps its original name (stats.decoder_contrast)
        for contrast, stem in H6_CONTRASTS:
            rows.append(cc("H6", ("H6, " if contrast.startswith("F2") else "") + contrast, f"{stem}{tok}", ds, "N8", "", _pick(matched_lr_all, dataset=ds, contrast=contrast)))
        for loss, stem, label in MITIGATION_LOSSES:
            rows.append(cc("N14", f"N14, {label}", f"N14-{stem}-{tok}", ds, "N14", "",
                           _pick(mitigation, dataset=ds, contrast=f"mitigation {loss}", model="all")))
    for block, ds, tok, _label, _real in EXT_DATASETS:
        for fm, model, kinds in (("N6", "dinov3_sat-dinov3_lvd", "core,mlr"), ("F1", "dinov3_sat-dinov3_lvd", "core"),
                                 ("F2", "gfm-resnet50", "core"), ("H5", "all", "core,dec")):
            rows.append(cc(fm, fm if fm != "H5" else "H5, three heads", f"{MS_STEM[fm]}{tok}", ds, block, kinds,
                           _pick(extension, dataset=ds, contrast=fm, model=model)))
    for r in rows:
        r.update(retention_reading(paired, r["family"], r["dataset"], fraction) if r["family"] in MS_FAMILIES and r["n"] >= 2
                 else dict(ret_n=0, ret_est=float("nan"), ret_tost_lo=float("nan"), ret_tost_hi=float("nan"),
                           ret_margin=float("nan"), ret_verdict=""))
    return pd.DataFrame(rows).reindex(columns=MS_COLS)


def row_open(comp: Any, r: dict[str, Any] | pd.Series) -> bool:
    """True while what a margin-sensitivity (or hardware-control) row rests on has pending jobs, so its value is
    provisional (analysis/completeness.py). Unknown completeness answers False."""
    if comp is None or not getattr(comp, "known", False):
        return False
    ds, block, kinds = str(r.get("dataset")), str(r.get("block") or ""), str(r.get("kinds") or "")
    if ds in DATASETS:
        grid = comp.main_grid_open(ds, ("clean", "L2"))
        if block == "A1":
            return grid
        if block == "N6":
            return grid or comp.arm_open("dinov3_sat", ds, MATCHED_LR["variant"], ("clean", "L2"))
        return grid or not comp.complete(block)
    return not comp.complete(block, kinds=tuple(k for k in kinds.split(",") if k) or None)


# ------------------------------------------------------------------ hardware
HW_COLS = ["contrast", "dataset", "subset", "classes", "n", "seeds", "n_all", "est", "ci_lo", "ci_hi", "tost_ci_lo", "tost_ci_hi",
           "verdict", "settle_class", "settle_runs", "settle_seeds"]
HW_SUBSETS = ("one class", "one class per model")
CONDITIONS = ("clean", *NOISE_TYPES)


def _arm_models(family: str) -> tuple[tuple[str, str, bool], ...]:
    """(model, variant, N6-arm filter) of every model of both arms of a contrast."""
    if family == "N6":
        return (("dinov3_sat", MATCHED_LR["variant"], True), ("dinov3_lvd", "", False))
    if family == "F2":
        return (*((m, "", False) for m in GFMS_F2), ("resnet50", "", False))
    raise ValueError(f"unknown family {family}")


def run_classes(paired: pd.DataFrame, family: str, dataset: str) -> pd.DataFrame:
    """One row per run a contrast rests on (the four L2 runs and the clean baseline of every model and seed): model,
    seed, condition, gpu class. The clean baseline is the run a noisy run was paired with (``clean_run_id``)."""
    gpu = dict(zip(paired["run_id"].astype(str), paired["gpu_name"].astype(str))) if "run_id" in paired.columns else {}
    rows = []
    for model, variant, n6 in _arm_models(family):
        src = n6_sat_rows(paired, dataset in DATASETS) if n6 else paired
        r = src[(src["model"] == model) & (src["dataset"] == dataset) & (src["variant"] == variant) & (src["level"] == "L2")
                & src["condition"].isin(list(NOISE_TYPES))]
        for x in r.itertuples():
            rows.append(dict(model=model, seed=int(x.seed), condition=x.condition, gpu=gpu_short(x.gpu_name)))
            cid = str(getattr(x, "clean_run_id", "") or "")
            if cid in gpu:
                rows.append(dict(model=model, seed=int(x.seed), condition="clean", gpu=gpu_short(gpu[cid])))
    out = pd.DataFrame(rows, columns=["model", "seed", "condition", "gpu"])
    return out.drop_duplicates().reset_index(drop=True)


def hardware_single_class(paired: pd.DataFrame, datasets: tuple[str, ...] = DATASETS, margin: float = 3.0,
                          planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """N6 and F2 recomputed on the seeds whose runs sit on ONE GPU class. Two subsets per contrast and dataset:
      'one class'            every run of the seed (both arms, clean and noisy) on one class: no hardware term at all
      'one class per model'  each model's runs of the seed (its clean run and its four noisy runs) on one class, the
                             models possibly on different classes: no mixed clean and noisy pair, the hardware term
                             between the arms stays
    Per row: the classes, n, the seeds, the contrast with its 95 % and 90 % intervals and the verdict at ``margin``
    (stats._contrast_row on the seed subset). n = 0 says no such subset exists. ``settle_runs`` is the smallest number
    of runs to repeat so that seeds 1..``planned`` of the whole contrast sit on one class (``settle_class``), and
    ``settle_seeds`` the seeds it would give."""
    rows: list[dict[str, Any]] = []
    for family in ("N6", "F2"):
        for ds in datasets:
            a, b = family_arm_series(paired, family, ds, "drop")
            a, b = ST._common(a, b) if len(a) and len(b) else (a.iloc[0:0], b.iloc[0:0])
            rc = run_classes(paired, family, ds)
            rc = rc[rc["seed"].isin([int(s) for s in a.index])]
            n_models = len(_arm_models(family))
            per_seed = rc.groupby("seed")["gpu"].agg(lambda x: tuple(sorted(set(x))))
            per_model = rc.groupby(["seed", "model"])["gpu"].nunique()
            complete = rc.groupby("seed").size() == n_models * len(CONDITIONS)     # every run of the seed has a known class
            strict = [s for s, g in per_seed.items() if len(g) == 1 and complete.get(s, False)]
            armwise = [s for s in per_seed.index if complete.get(s, False) and (per_model.loc[s] == 1).all()]
            # runs to repeat so that seeds 1..planned sit on one class
            want = rc[rc["seed"] <= planned]
            n_want = n_models * len(CONDITIONS) * planned
            best = min(((n_want - int((want["gpu"] == c).sum()), c) for c in sorted(set(rc["gpu"]))), default=(n_want, ""))
            for name, seeds in zip(HW_SUBSETS, (strict, armwise)):
                seeds = sorted(seeds)
                cr = ST._contrast_row(a.loc[seeds], b.loc[seeds], margin) if seeds else ST._contrast_row(a.iloc[0:0], b.iloc[0:0], margin)
                classes = sorted({g for s in seeds for g in per_seed.get(s, ())})
                rows.append(dict(contrast=family, dataset=ds, subset=name, classes=" / ".join(classes), n=len(seeds),
                                 seeds=",".join(str(s) for s in seeds), n_all=len(a), est=cr["est"], ci_lo=cr["ci_lo"],
                                 ci_hi=cr["ci_hi"], tost_ci_lo=cr["tost_ci_lo"], tost_ci_hi=cr["tost_ci_hi"],
                                 verdict=read_verdict(cr["ci_lo"], cr["ci_hi"], cr["tost_ci_lo"], cr["tost_ci_hi"], margin)
                                 if len(seeds) >= 2 else "",
                                 settle_class=best[1], settle_runs=int(best[0]), settle_seeds=planned))
    return pd.DataFrame(rows).reindex(columns=HW_COLS)


DUP_KEY = ["model", "dataset", "condition", "level", "seed", "noise_seed", "variant", "config_hash"]
DUP_COLS = ["scope", "quantity", "model", "dataset", "condition", "level", "seed", "variant", "blocks", "max_epochs", "n_runs",
            "n_classes", "classes", "n_commits", "between_abs", "between_n", "within_abs", "within_n", "signed", "signed_n",
            "ref_class", "n_groups"]


def _pairs(g: pd.DataFrame, value: str, ref: str) -> dict[str, Any]:
    """Pairs of runs of one group: mean absolute difference (points) across classes and within a class, and the mean
    signed difference (other class minus ``ref``) over the pairs that hold a ``ref`` run."""
    between, within, signed = [], [], []
    v, c = g[value].to_numpy(dtype=float) * 100.0, g["cls"].tolist()
    for i, j in itertools.combinations(range(len(g)), 2):
        d = v[i] - v[j]
        if c[i] == c[j]:
            within.append(abs(d))
        else:
            between.append(abs(d))
            if c[j] == ref:
                signed.append(d)
            elif c[i] == ref:
                signed.append(-d)
    mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
    return dict(between_abs=mean(between), between_n=len(between), within_abs=mean(within), within_n=len(within),
                signed=mean(signed), signed_n=len(signed))


def _max_epochs(overrides: Any) -> float:
    try:
        return float(json.loads(overrides).get("max_epochs"))
    except (TypeError, ValueError, AttributeError):
        return float("nan")


def hardware_duplicates(manifest: pd.DataFrame | None) -> pd.DataFrame:
    """Every finished run of the manifest, the excluded probe and timing runs included, searched for the same
    configuration (model, dataset, condition, level, seed, noise seed, variant, config hash) run on two GPU classes.
    A second directory of one and the same run (same host, test mIoU and wall time: the 'duplicate of a newer run'
    copies) is one run. Rows: scope 'group', one per configuration found on two classes or more (the mean absolute
    difference in test mIoU between runs on different classes and between runs on the same class, in points, and the
    signed difference other class minus the reference class), and scope 'all', the mean of those over the groups, each
    group counting once. quantity 'test mIoU' is that; quantity 'paired drop' is the same for the drop of a noisy
    configuration against the clean configuration of the same model, dataset, seed and variant on the same class
    (class mean clean mIoU minus class mean noisy mIoU), which needs a noisy AND a clean duplicate. ``ref_class`` is the
    class with the most runs in the groups. The within-class value is the run-to-run spread on one class: only what the
    across-class value adds to it is a hardware term."""
    empty = pd.DataFrame(columns=DUP_COLS)
    if manifest is None or not len(manifest):
        return empty
    m = manifest.copy()
    # the N17 hardware replicates repeat N6-contrast cells on a second class by design. They are read by
    # later_blocks.hardware_replicates only and never count here (this table is the duplicates the fleet left by chance).
    m = m[m["block"].astype(str) != HARDWARE_REPLICATE_BLOCK] if "block" in m.columns else m
    for c in ("variant", "level", "overrides", "config_hash", "noise_seed"):
        m[c] = m[c].fillna("") if c in m.columns else ""
    m = m[pd.to_numeric(m["test_miou"], errors="coerce").notna()]
    m = m.drop_duplicates(DUP_KEY + [c for c in ("host", "test_miou", "wall_min") if c in m.columns])
    m["cls"] = m["gpu_name"].astype(str).map(gpu_short)
    groups = [(k, g) for k, g in m.groupby(DUP_KEY, sort=True, dropna=False) if g["cls"].nunique() >= 2]
    if not groups:
        out = [dict(scope="all", quantity=q, n_groups=0, n_runs=0, n_classes=0, between_n=0, within_n=0, signed_n=0)
               for q in ("test mIoU", "paired drop")]
        return pd.DataFrame(out).reindex(columns=DUP_COLS)
    allg = pd.concat([g for _k, g in groups])
    ref = str(allg["cls"].value_counts().sort_index().idxmax())
    rows: list[dict[str, Any]] = []
    for k, g in groups:
        rows.append(dict(scope="group", quantity="test mIoU", **dict(zip(DUP_KEY[:5], k[:5])), variant=k[6],
                         blocks=",".join(sorted(set(g["block"].astype(str)))), max_epochs=_max_epochs(g["overrides"].iloc[0]),
                         n_runs=len(g), n_classes=g["cls"].nunique(), classes=" / ".join(sorted(set(g["cls"]))),
                         n_commits=g["git_commit"].nunique() if "git_commit" in g.columns else np.nan,
                         ref_class=ref, n_groups=1, **_pairs(g, "test_miou", ref)))
    # paired drop: a noisy group and the clean configuration of the same model, dataset, seed and variant, per class
    drops: list[dict[str, Any]] = []
    for k, g in groups:
        if k[2] == "clean":
            continue
        cl = m[(m["model"] == k[0]) & (m["dataset"] == k[1]) & (m["condition"] == "clean") & (m["seed"] == k[4]) & (m["variant"] == k[6])]
        cm, nm = cl.groupby("cls")["test_miou"].mean(), g.groupby("cls")["test_miou"].mean()
        both = sorted(set(cm.index) & set(nm.index))
        if len(both) < 2:
            continue
        d = pd.DataFrame(dict(cls=both, drop=[float(cm[c] - nm[c]) for c in both]))
        drops.append(dict(scope="group", quantity="paired drop", **dict(zip(DUP_KEY[:5], k[:5])), variant=k[6],
                          blocks=",".join(sorted(set(g["block"].astype(str)))), n_runs=len(g) + len(cl[cl["cls"].isin(both)]),
                          n_classes=len(both), classes=" / ".join(both), ref_class=ref, n_groups=1, **_pairs(d, "drop", ref)))
    for q, rr in (("test mIoU", rows), ("paired drop", drops)):
        d = pd.DataFrame(rr)
        col = lambda c: float(d[c].mean()) if len(d) and d[c].notna().any() else float("nan")  # noqa: E731
        tot = lambda c: int(d[c].sum()) if len(d) else 0  # noqa: E731
        ep = set(d["max_epochs"].dropna()) if len(d) and "max_epochs" in d.columns else set()
        rr.append(dict(scope="all", quantity=q, n_groups=len(d), n_runs=tot("n_runs"),
                       n_classes=len({c for x in d["classes"] for c in x.split(" / ")}) if len(d) else 0,
                       classes=" / ".join(sorted({c for x in d["classes"] for c in x.split(" / ")})) if len(d) else "",
                       blocks=",".join(sorted({b for x in d["blocks"] for b in str(x).split(",")})) if len(d) else "",
                       max_epochs=ep.pop() if len(ep) == 1 else float("nan"),
                       between_abs=col("between_abs"), between_n=tot("between_n"), within_abs=col("within_abs"),
                       within_n=tot("within_n"), signed=col("signed"), signed_n=tot("signed_n"), ref_class=ref))
    return pd.DataFrame(rows + drops).reindex(columns=DUP_COLS)


def replicate_runs_needed(models: int = 2, seeds: int = PLANNED_SEEDS, noisy_types: int = 1) -> int:
    """Runs that would identify the hardware term of a paired drop on one dataset: ``models`` models x (the clean run and
    ``noisy_types`` L2 types) x ``seeds`` seeds, repeated once on a second GPU class (the design:
    DINOv3-SAT and ResNet-50, clean and one L2 type, five seeds, 20 runs per dataset)."""
    return models * (1 + noisy_types) * seeds


# ------------------------------------------------------------------ H7 at matched label quality
RI_TYPES = (*NOISE_TYPES, "mean")          # 'mean' is the mean drop over the four types
RI_COLS = [*ST.CONTRAST_COLS, "label_miou", "flag", "gap", "levels", "level_miou", "sim_level_drops"]


def interp_at(points: list[tuple[float, float]], q: float) -> tuple[float, str, float]:
    """(value at ``q``, 'interpolated' | 'extrapolated', distance outside the range). ``points`` are (label mIoU, drop)
    pairs. Piecewise linear between the points. Outside them the nearest segment is continued, the value is flagged
    extrapolated and the distance of ``q`` to the nearest point is returned (0 inside)."""
    pts = sorted(points)
    xs, ys = np.array([p[0] for p in pts], dtype=float), np.array([p[1] for p in pts], dtype=float)
    if len(xs) < 2 or not math.isfinite(q):
        return float("nan"), "", float("nan")
    if xs[0] <= q <= xs[-1]:
        return float(np.interp(q, xs, ys)), "interpolated", 0.0
    i, j = (0, 1) if q < xs[0] else (-2, -1)
    slope = (ys[j] - ys[i]) / (xs[j] - xs[i])
    edge = 0 if q < xs[0] else -1
    return float(ys[edge] + slope * (q - xs[edge])), "extrapolated", float(abs(q - xs[edge]))


def level_targets(calib_dir: Path, dataset: str, with_lr: bool) -> dict[str, float]:
    """Label-mIoU target of every simulated level of ``dataset`` (calibration_<dataset>.json 'targets'), and of the
    realistic level LR (lr_level.json 'target_miou') when ``with_lr``."""
    cf = Path(calib_dir) / f"calibration_{dataset}.json"
    out = {k: float(v) for k, v in (json.loads(cf.read_text()).get("targets") or {}).items() if k in ("L1", "L2")} if cf.exists() else {}
    lf = Path(calib_dir) / "lr_level.json"
    if with_lr and lf.exists():
        out[LR_LEVEL] = float(json.loads(lf.read_text())["target_miou"])
    return out


def _unit_drops(paired: pd.DataFrame, dataset: str, models: tuple[str, ...], level: str, typ: str) -> pd.Series:
    """Drop of every (model, seed) unit of the main arm at ``level`` under ``typ`` ('mean': the mean over the four
    types, units with all four), indexed 'model/seed'."""
    r = paired[(paired["dataset"] == dataset) & paired["model"].isin(list(models)) & (paired["variant"] == "") & (paired["level"] == level)
               & paired["condition"].isin(list(NOISE_TYPES))].dropna(subset=["drop"])
    if not len(r):
        return pd.Series(dtype=float)
    w = r.pivot_table(index=["model", "seed"], columns="condition", values="drop", aggfunc="first")
    s = w.reindex(columns=list(NOISE_TYPES)).dropna().mean(axis=1) if typ == "mean" else (w[typ].dropna() if typ in w.columns else pd.Series(dtype=float))
    s.index = [f"{a}/{int(b)}" for a, b in s.index]
    return s.astype(float)


def real_units(paired: pd.DataFrame, dataset: str, real: str, models: tuple[str, ...]) -> pd.Series:
    """Drop under the real label per (model, seed), indexed 'model/seed'. On a coverage dataset (D_REALCOV) a unit that
    has a run on the covered tiles and an earlier full-subset run counts once, with the covered-tile run."""
    r = paired[(paired["dataset"] == dataset) & (paired["level"] == REAL_LEVEL) & (paired["condition"] == real)
               & paired["model"].isin(list(models))].dropna(subset=["drop"]).copy()
    if not len(r):
        return pd.Series(dtype=float)
    r["_o"] = (r["variant"] != REALCOV_VARIANT).astype(int) if dataset in D_REALCOV else 0
    r = r.sort_values("_o", kind="stable").drop_duplicates(["model", "seed"])
    return pd.Series(r["drop"].to_numpy(dtype=float), index=[f"{a}/{int(b)}" for a, b in zip(r["model"], r["seed"])])


def real_matched_interp(paired: pd.DataFrame, calib_dir: Path | None = Path("configs/noise"), models: tuple[str, ...] = CORE_MODELS,
                        margin: float = 3.0, ext: tuple[tuple[str, str, str, str, str | None], ...] = EXT_DATASETS) -> pd.DataFrame:
    """H7 at matched label quality from the existing runs. Per real-pair dataset and error type (and the mean over
    the four types): the simulated drop of every (model, seed) unit as a function of label mIoU, through the points
    (1, 0) (clean labels, no drop by the definition of the paired drop), L1, L2 and, where the dataset has main-arm runs
    at it, the realistic level LR, each at its calibration target. The function is read at the measured label mIoU of
    the real pair (configs/noise/real_<dataset>_<pair>.json): linear interpolation inside the range of the levels,
    linear continuation of the last segment outside it, flagged 'extrapolated' with the distance in label mIoU
    (``gap``). The contrast is the real-label drop minus that value per unit (stats._contrast_row: paired t, TOST, MDE).
    A unit needs the real-label run and every simulated level of the dataset. n = 0 while a dataset has not run."""
    rows: list[dict[str, Any]] = []
    for block, ds, _tok, _label, real in ext:
        if not real:
            continue
        rf = Path(calib_dir) / f"real_{ds}_{real}.json" if calib_dir is not None else None
        q = float(json.loads(rf.read_text())["label_miou"]) if rf is not None and rf.exists() else float("nan")
        has_lr = bool(len(paired[(paired["dataset"] == ds) & (paired["level"] == LR_LEVEL) & (paired["variant"] == "")]))
        targets = level_targets(calib_dir, ds, has_lr) if calib_dir is not None else {}
        ru = real_units(paired, ds, real, models)
        for typ in RI_TYPES:
            lv = {k: _unit_drops(paired, ds, models, k, typ) for k in targets}
            units = sorted(set.intersection(*[set(s.index) for s in lv.values()])) if lv and all(len(s) for s in lv.values()) else []
            vals, flag, gap = {}, "", float("nan")
            for u in units:
                v, flag, gap = interp_at([(1.0, 0.0), *[(targets[k], float(lv[k][u])) for k in targets]], q)
                vals[u] = v
            if not units and len(targets) and math.isfinite(q):     # the flag is a property of the design, known before the runs
                _v, flag, gap = interp_at([(1.0, 0.0), *[(t, 0.0) for t in targets.values()]], q)
            sim = pd.Series(vals, dtype=float)
            r = ST._contrast_row(ru, sim, margin, dataset=ds, contrast="real - interpolated", model="all", quantity=typ)
            r.update(note=block, label_miou=q, flag=flag, gap=gap, levels=",".join(sorted(targets)),
                     level_miou=",".join(f"{targets[k]:.3f}" for k in sorted(targets)),
                     sim_level_drops=",".join(f"{float(lv[k].loc[units].mean()):.2f}" for k in sorted(targets)) if units else "")
            rows.append(r)
    return pd.DataFrame(rows).reindex(columns=RI_COLS)


# ------------------------------------------------------------------ rank agreement
RANK_BOOT, RANK_PERM, RANK_SEED = 2000, 10000, 20261111
RANK_COLS = ["scope", "dataset", "n", "n_datasets", "min_seeds", "rho", "rho_lo", "rho_hi", "rho_p", "tau", "tau_lo", "tau_hi",
             "slope", "slope_lo", "slope_hi", "pearson", "block"]
POINT_COLS = ["dataset", "model", "variant", "n_seeds", "clean", "noisy", "drop"]


def encoders_of(dataset: str) -> tuple[tuple[str, str], ...]:
    """(model, main variant) of every encoder of a dataset: the five core models and, on the core datasets, the four
    further encoders of the extension blocks S3 to S6 (stats.STRETCH)."""
    core = tuple((m, "") for m in CORE_MODELS)
    return (*core, *ST.STRETCH.items()) if dataset in DATASETS else core


def seed_points(paired: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Per encoder and seed: clean test mIoU and noisy test mIoU (the mean over the four types at L2), in points. A seed
    counts when all four noisy runs and their clean baseline exist."""
    rows = []
    for model, variant in encoders_of(dataset):
        r = paired[(paired["model"] == model) & (paired["dataset"] == dataset) & (paired["variant"] == variant) & (paired["level"] == "L2")
                   & paired["condition"].isin(list(NOISE_TYPES))].dropna(subset=["miou", "clean_miou"])
        if not len(r):
            continue
        w = r.pivot_table(index="seed", columns="condition", values="miou", aggfunc="first").reindex(columns=list(NOISE_TYPES)).dropna()
        c = r.groupby("seed")["clean_miou"].first()
        for s in w.index:
            rows.append(dict(dataset=dataset, model=model, variant=variant, seed=int(s), clean=100.0 * float(c[s]),
                             noisy=100.0 * float(w.loc[s].mean())))
    return pd.DataFrame(rows, columns=["dataset", "model", "variant", "seed", "clean", "noisy"])


def _rank_stats(clean: np.ndarray, noisy: np.ndarray) -> tuple[float, float, float, float]:
    """(Spearman rho, Kendall tau-b, slope of the drop on the clean mIoU, Pearson r) over encoders."""
    if len(clean) < 3 or np.ptp(clean) == 0 or np.ptp(noisy) == 0:
        return (float("nan"),) * 4
    rho, tau = float(sps.spearmanr(clean, noisy)[0]), float(sps.kendalltau(clean, noisy)[0])
    slope = float(np.polyfit(clean, clean - noisy, 1)[0])
    return rho, tau, slope, float(np.corrcoef(clean, noisy)[0, 1])


def _boot_means(pts: pd.DataFrame, rng: np.random.Generator, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap of the encoder means over seeds: seeds resampled with replacement within each encoder, the clean and
    the noisy value of a seed kept together. Returns (n_boot, n_encoders) arrays of clean and noisy means."""
    cl, no = [], []
    for _m, g in pts.groupby(["model", "variant"], sort=False):
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        cl.append(g["clean"].to_numpy()[idx].mean(axis=1))
        no.append(g["noisy"].to_numpy()[idx].mean(axis=1))
    return np.array(cl).T, np.array(no).T


def _perm_p(clean: np.ndarray, noisy: np.ndarray, rng: np.random.Generator, n_perm: int) -> float:
    """One-sided permutation p of Spearman's rho (H1: positive agreement): the share of relabelings of the encoders
    whose rho is at least the observed one. Exact over all n! orders up to eight encoders, Monte Carlo above."""
    ra, rb = sps.rankdata(clean), sps.rankdata(noisy)
    obs = float(np.corrcoef(ra, rb)[0, 1])
    n = len(ra)
    if n <= 8:
        perms = np.array(list(itertools.permutations(range(n))))
    else:
        perms = np.array([rng.permutation(n) for _ in range(n_perm)])
    rb_c = rb - rb.mean()
    ra_c = ra - ra.mean()
    r = (ra_c[perms] @ rb_c) / math.sqrt(float(ra_c @ ra_c) * float(rb_c @ rb_c))
    hits = int((r >= obs - 1e-12).sum())
    return hits / len(perms) if n <= 8 else (hits + 1) / (len(perms) + 1)


def rank_agreement(paired: pd.DataFrame, n_boot: int = RANK_BOOT, n_perm: int = RANK_PERM, seed: int = RANK_SEED,
                   min_seeds: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does the clean-label ranking of the encoders predict their ranking under label errors? Per dataset, over its
    encoders (nine on a core dataset, the five core models on an extension dataset): Spearman's rho and Kendall's tau-b
    between the mean clean test mIoU and the mean noisy test mIoU (the four types at L2), the slope of the L2 drop on
    the clean mIoU (points of drop per point of clean mIoU, least squares over encoders) and Pearson's r. Intervals: the
    2.5 and 97.5 percentiles of a bootstrap over seeds within each encoder (``n_boot`` draws, fixed generator seed), so
    they say how far the seed-to-seed spread can move the ranking, not how far another set of encoders would. ``rho_p``
    is the one-sided permutation p of rho. A dataset counts when every encoder has ``min_seeds`` seeds with all four
    types. Pooled rows ('core': the two core datasets, 'all': every dataset that counts) are the mean of the
    per-dataset values, each dataset once, with the interval from the same bootstrap draws.
    Returns (the summary, the encoder points the figure plots)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    points: list[pd.DataFrame] = []
    boots: dict[str, np.ndarray] = {}
    names = (*((ds, "A1") for ds in DATASETS), *((ds, block) for block, ds, *_ in EXT_DATASETS))
    for ds, block in names:
        pts = seed_points(paired, ds)
        ns = pts.groupby(["model", "variant"]).size() if len(pts) else pd.Series(dtype=int)
        ok = len(ns) == len(encoders_of(ds)) and int(ns.min()) >= min_seeds
        if not ok:
            rows.append(dict(scope="dataset", dataset=ds, n=0, n_datasets=0, min_seeds=int(ns.min()) if len(ns) else 0, block=block))
            continue
        mean = pts.groupby(["model", "variant"], sort=False)[["clean", "noisy"]].mean()
        cl, no = mean["clean"].to_numpy(), mean["noisy"].to_numpy()
        rho, tau, slope, pear = _rank_stats(cl, no)
        bc, bn = _boot_means(pts, rng, n_boot)
        b = np.array([_rank_stats(x, y)[:3] for x, y in zip(bc, bn)])
        boots[ds] = b
        lo, hi = np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
        rows.append(dict(scope="dataset", dataset=ds, n=len(cl), n_datasets=1, min_seeds=int(ns.min()), rho=rho, rho_lo=lo[0],
                         rho_hi=hi[0], rho_p=_perm_p(cl, no, rng, n_perm), tau=tau, tau_lo=lo[1], tau_hi=hi[1], slope=slope,
                         slope_lo=lo[2], slope_hi=hi[2], pearson=pear, block=block))
        p = mean.reset_index()
        p.insert(0, "dataset", ds)
        p["n_seeds"] = [int(ns[(m, v)]) for m, v in zip(p["model"], p["variant"])]
        p["drop"] = p["clean"] - p["noisy"]
        points.append(p)
    done = {r["dataset"]: r for r in rows if r["n"]}
    for scope, members in (("core", [d for d in DATASETS if d in done]), ("all", list(done))):
        if not members:
            rows.append(dict(scope=scope, dataset=scope, n=0, n_datasets=0, min_seeds=0, block=""))
            continue
        b = np.nanmean(np.stack([boots[d] for d in members]), axis=0)
        lo, hi = np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
        mean_of = lambda k: float(np.mean([done[d][k] for d in members]))  # noqa: E731
        rows.append(dict(scope=scope, dataset=scope, n=int(sum(done[d]["n"] for d in members)), n_datasets=len(members),
                         min_seeds=int(min(done[d]["min_seeds"] for d in members)), rho=mean_of("rho"), rho_lo=lo[0], rho_hi=hi[0],
                         tau=mean_of("tau"), tau_lo=lo[1], tau_hi=hi[1], slope=mean_of("slope"), slope_lo=lo[2], slope_hi=hi[2],
                         pearson=mean_of("pearson"), block=",".join(done[d]["block"] for d in members)))
    pt = pd.concat(points, ignore_index=True).reindex(columns=POINT_COLS) if points else pd.DataFrame(columns=POINT_COLS)
    return pd.DataFrame(rows).reindex(columns=RANK_COLS), pt


# ------------------------------------------------------------------ the tables of one run
TABLE_FILES = {"margin_sensitivity": "stats_margin_sensitivity", "hardware_control": "stats_hardware_control",
               "hardware_duplicates": "stats_hardware_duplicates", "real_interp": "stats_real_interp",
               "rank_agreement": "stats_rank_agreement", "rank_points": "stats_rank_points"}


def run_all(paired: pd.DataFrame, fam: pd.DataFrame, extra: dict[str, pd.DataFrame], manifest: Path | None,
            calib_dir: Path | None = Path("configs/noise")) -> dict[str, pd.DataFrame]:
    """Every table of this module from the paired runs, the tables ``analysis.stats run`` has just computed (``extra``)
    and the run manifest (the only source of the excluded probe and timing runs)."""
    man = pd.read_csv(manifest, low_memory=False, keep_default_na=False, na_values=[""]) if manifest is not None and Path(manifest).exists() else None
    rank, points = rank_agreement(paired)
    return {"margin_sensitivity": margin_sensitivity(paired, fam, extra.get("matched_lr"), extra.get("decoder"),
                                                     extra.get("matched_lr_all"), extra.get("mitigation"), extra.get("extension")),
            "hardware_control": hardware_single_class(paired),
            "hardware_duplicates": hardware_duplicates(man),
            "real_interp": real_matched_interp(paired, calib_dir),
            "rank_agreement": rank, "rank_points": points}
