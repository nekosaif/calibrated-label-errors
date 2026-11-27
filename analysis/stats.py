"""Confirmatory and secondary statistics.

Primary inference: paired t on per-seed contrasts (df = n - 1, 4 at n = 5), Holm within
families F1-F4 (2 tests each, one per dataset). Welch t on the same arms is a sensitivity
analysis. The mixed model is secondary and uses statsmodels (approximate: no
Kenward-Roger df).

Input is the per-run paired table written by ``analysis.aggregate`` (``tables/paired.csv``).
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats as sps

from .constants import (CORE_DESIGN_BLOCKS, CORE_MODELS, D_DECODER_MODELS, D_DECODERS, DATASETS, DECODER_PAIRS, DECODERS,
                        EXT_DATASETS, F3_MODELS, GFMS_F2, LR_LEVEL, MATCHED_ARMS, MATCHED_LR, MITIGATION_LOSSES,
                        NOISE_TYPES, PLANNED_SEEDS, REAL_LEVEL, REAL_MATCHED_TYPE, SEED_EXTENSION, STRETCH_DESIGN_BLOCKS,
                        gpu_short)

# ------------------------------------------------------------------ primitives


def t_ci(x: Any, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lower, upper) of a t interval with df = n - 1; bounds are NaN for n < 2."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(a.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = float(sps.t.ppf(0.5 + level / 2, n - 1) * a.std(ddof=1) / math.sqrt(n))
    return m, m - h, m + h


def paired_t(d: Any, level: float = 0.95) -> dict[str, float]:
    """One-sample t test of the per-seed contrast d against 0 (two-sided)."""
    a = np.asarray(d, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    m, lo, hi = t_ci(a, level)
    if n < 2:
        return dict(n=n, mean=m, sd=float("nan"), t=float("nan"), df=n - 1, p=float("nan"), ci_lo=lo, ci_hi=hi)
    sd = float(a.std(ddof=1))
    if sd == 0.0:
        t, p = (math.inf if m > 0 else -math.inf if m < 0 else float("nan")), (0.0 if m != 0 else 1.0)
    else:
        t = m / (sd / math.sqrt(n))
        p = float(2 * sps.t.sf(abs(t), n - 1))
    return dict(n=n, mean=m, sd=sd, t=float(t), df=n - 1, p=p, ci_lo=lo, ci_hi=hi)


def welch_t(a: Any, b: Any) -> dict[str, float]:
    """Welch t test between two independent samples (sensitivity analysis)."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return dict(t=float("nan"), df=float("nan"), p=float("nan"))
    r = sps.ttest_ind(x, y, equal_var=False)
    return dict(t=float(r.statistic), df=float(r.df), p=float(r.pvalue))


def tost_paired(d: Any, margin: float, alpha: float = 0.05) -> dict[str, float]:
    """Two one-sided tests of equivalence within +-margin on a per-seed contrast.

    ``p`` is max of the two one-sided p-values; equivalence is declared when p < alpha,
    which is the same as the (1 - 2 alpha) CI lying inside (-margin, margin).
    """
    a = np.asarray(d, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 2:
        return dict(n=n, p=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"), equivalent=False)
    m, sd = float(a.mean()), float(a.std(ddof=1))
    se = sd / math.sqrt(n)
    if se == 0.0:
        p = 0.0 if abs(m) < margin else 1.0
    else:
        p = float(max(sps.t.sf((m + margin) / se, n - 1), sps.t.cdf((m - margin) / se, n - 1)))
    _, lo, hi = t_ci(a, 1 - 2 * alpha)
    return dict(n=n, p=p, ci_lo=lo, ci_hi=hi, equivalent=bool(p < alpha))


def holm(pvals: list[float], m: int | None = None) -> list[float]:
    """Holm step-down adjusted p-values (input order preserved, NaN stays NaN).

    ``m`` is the planned family size; if larger than the number of available tests the
    missing tests are treated as non-rejections (conservative).
    """
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    m = max(m or 0, len(idx))
    order = sorted(idx, key=lambda i: pvals[i])
    out = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        out[i] = running
    return out


def mde_paired(sd_d: float, n: int = 5, alpha: float = 0.025, power: float = 0.80) -> float:
    """Minimum detectable true mean contrast for a two-sided paired t at level alpha.

    Solves the noncentral-t power equation. n = 5, alpha = 0.025, power = 0.8 gives about
    2.1 x sd_d; n = 8 about 1.4 x sd_d.
    """
    df = n - 1
    tcrit = sps.t.ppf(1 - alpha / 2, df)

    def gap(ncp: float) -> float:
        lower = float(np.nan_to_num(sps.nct.cdf(-tcrit, df, ncp), nan=0.0))  # NaN in scipy for large ncp; tail is ~0 there
        return float(sps.nct.sf(tcrit, df, ncp)) + lower - power

    if n < 2 or not np.isfinite(sd_d):
        return float("nan")
    for hi in (15.0, 60.0, 250.0):
        if gap(hi) > 0:
            ncp = optimize.brentq(gap, 0.0, hi)
            return float(ncp / math.sqrt(n) * sd_d)
    return float("nan")  # power not reachable (e.g. n = 2)


def break_even_ratio(miou_clean_frac: float, miou_clean_full: float, miou_noisy_full: float,
                     frac: float = 0.25) -> dict[str, float]:
    """A4 break-even clean:noisy cost ratio.

    Clean mIoU is interpolated log-linearly in label fraction between ``frac`` (A4 arm) and
    1.0 (main grid). f* is the clean fraction whose mIoU equals the 100%-noisy mIoU and the
    ratio is 1 / f*. ``extrapolated`` flags f* outside [frac, 1]. NaN if the clean mIoU does
    not increase with label fraction.
    """
    if not miou_clean_full > miou_clean_frac:
        return dict(f_star=float("nan"), ratio=float("nan"), extrapolated=True)
    u = (miou_noisy_full - miou_clean_frac) / (miou_clean_full - miou_clean_frac)
    f_star = float(math.exp(math.log(frac) + u * (0.0 - math.log(frac))))
    return dict(f_star=f_star, ratio=1.0 / f_star, extrapolated=bool(f_star < frac or f_star > 1.0))


# ------------------------------------------------------------ contrasts per seed


def _rows(paired: pd.DataFrame, **kw: Any) -> pd.DataFrame:
    m = pd.Series(True, index=paired.index)
    for k, v in kw.items():
        m &= paired[k].isin(v) if isinstance(v, (list, tuple, set)) else paired[k] == v
    return paired[m]


def type_avg_drop(paired: pd.DataFrame, model: str, dataset: str, variant: str = "",
                  types: tuple[str, ...] = NOISE_TYPES, level: str = "L2") -> pd.Series:
    """Per-seed paired drop (points) averaged over ``types``; seeds missing any type are dropped."""
    r = _rows(paired, model=model, dataset=dataset, variant=variant, level=level, condition=list(types))
    wide = r.pivot_table(index="seed", columns="condition", values="drop", aggfunc="first")
    wide = wide.reindex(columns=list(types))
    return wide.dropna().mean(axis=1)


def _common(*series: pd.Series) -> list[pd.Series]:
    seeds = sorted(set.intersection(*[set(s.index) for s in series])) if series else []
    return [s.loc[seeds] for s in series]


def _mean_across(series: list[pd.Series]) -> pd.Series:
    cs = _common(*series)
    return sum(cs) / len(cs)


def _planned(x: pd.Series | pd.DataFrame, planned: int = PLANNED_SEEDS) -> pd.Series | pd.DataFrame:
    """Seeds 1..``planned`` only: a per-seed Series (seed index) or a run-row frame (``seed`` column).

    The reference arm of a later contrast (the A1 cells: UNet in the decoder tables, cross-entropy in N14, L1 / L2
    in N12, the main-rate arm in N8) has seeds 6-8 on burn_scars since N5 / N13, while every later block
    runs seeds 1-5 (grid.yaml ``seeds``). A reference shared by several arms (the pooled UNet row, the N8 rate arms) is
    therefore restricted to the planned seeds, so the columns of a complete block difference to the paired contrast; a
    reference next to one arm takes that arm's seeds (ref_seeds). The 8-seed pool stays in F1 / F2 (run_families) and in
    seed_extension, which use it on purpose."""
    if isinstance(x, pd.DataFrame):
        return x[x["seed"].astype(int) <= planned] if "seed" in x.columns else x
    return x[[int(i) <= planned for i in x.index]] if len(x) else x


def ref_seeds(arms: list[pd.Series], planned: int = PLANNED_SEEDS) -> set[int]:
    """Seeds of a reference column reported next to the ``arms`` it is compared with (per-seed Series, seed index): the
    seeds those arms have run (their union), or 1..``planned`` while none has. With one arm (N12's LR next to L1 / L2, a
    loss next to cross-entropy while the other loss has not run) the reported columns then difference exactly to the
    seed-paired contrast; with several partial arms of different seeds only once they are complete."""
    seen = {int(i) for a in arms for i in a.index}
    return seen or set(range(1, planned + 1))


def _on(x: pd.Series | pd.DataFrame, seeds: set[int]) -> pd.Series | pd.DataFrame:
    """``x`` (per-seed Series, or run rows with a ``seed`` column) on ``seeds`` only."""
    if isinstance(x, pd.DataFrame):
        return x[x["seed"].astype(int).isin(seeds)] if "seed" in x.columns else x
    return x[[int(i) in seeds for i in x.index]] if len(x) else x


def _frozen_variant(paired: pd.DataFrame) -> str:
    return "frozen_encoder=true"


def _subset_variant(paired: pd.DataFrame) -> str:
    """Variant of the A4 25 %-clean arm (F4). The D-block REAL-coverage subset ('train_subset=realcov', kuro_siwo's
    REAL arm and its clean baseline) is a different subset and never the 25 % arm."""
    v = sorted({x for x in paired["variant"].unique() if x.startswith("train_subset=") and x != "train_subset=realcov"})
    if len(v) != 1:
        raise ValueError(f"F4 needs exactly one train_subset variant for the 25% arm, found {v}")
    return v[0]


def family_arms(paired: pd.DataFrame, family: str, dataset: str, worst: dict[str, str]) -> tuple[pd.Series, pd.Series]:
    """Per-seed arms (a, b) whose difference a - b is the family contrast."""
    if family == "F1":
        return _common(type_avg_drop(paired, "dinov3_sat", dataset), type_avg_drop(paired, "dinov3_lvd", dataset))
    if family == "F2":
        gfm = _mean_across([type_avg_drop(paired, m, dataset) for m in GFMS_F2])
        return _common(gfm, type_avg_drop(paired, "resnet50", dataset))
    if family == "F3":
        w = worst[dataset]
        fz, fl = [], []
        for m in F3_MODELS:
            for var, bucket in ((_frozen_variant(paired), fz), ("", fl)):
                r = _rows(paired, model=m, dataset=dataset, variant=var, level="L2", condition=w)
                bucket.append(r.set_index("seed")["drop"])
        return _common(_mean_across(fz), _mean_across(fl))
    if family == "F4":
        w = worst[dataset]
        sv = _subset_variant(paired)
        a, b = [], []
        for m in CORE_MODELS:
            ra = _rows(paired, model=m, dataset=dataset, variant=sv, condition="clean")
            rb = _rows(paired, model=m, dataset=dataset, variant="", level="L2", condition=w)
            a.append(ra.set_index("seed")["miou"] * 100.0)
            b.append(rb.set_index("seed")["miou"] * 100.0)
        return _common(_mean_across(a), _mean_across(b))
    raise ValueError(f"unknown family {family}")


def run_families(paired: pd.DataFrame, worst: dict[str, str], datasets: tuple[str, ...] = DATASETS,
                 families: tuple[str, ...] = ("F1", "F2", "F3", "F4"), tost_margin: float = 3.0,
                 alpha: float = 0.05, min_n: int = 2, planned_n: int = 5) -> pd.DataFrame:
    """Confirmatory tests: paired t per dataset, Holm within each family, TOST per family, Welch sensitivity.

    F4 compares mIoU (points) of the 25%-clean arm against the 100%-noisy arm at the worst
    L2 type, so its estimate is a difference of mIoUs, not of drops.

    A test with fewer than ``min_n`` common seeds is not run: it gets a row with
    ``test='skipped'`` and the reason in ``note``. Rows with n < ``planned_n`` are marked
    preliminary in ``note``. Holm uses the planned family size (one test per dataset), so a
    skipped test counts as a non-rejection.
    """
    rows: list[dict[str, Any]] = []
    for fam in families:
        fam_rows: list[dict[str, Any]] = []
        for ds in datasets:
            try:
                a, b = family_arms(paired, fam, ds, worst)
            except (KeyError, ValueError, ZeroDivisionError) as e:  # arm or worst type missing
                rows.append(dict(family=fam, dataset=ds, test="skipped", n=0,
                                 note=f"insufficient data: {type(e).__name__} {e}".strip()))
                continue
            d = (a - b).to_numpy()
            if len(d) < min_n:
                rows.append(dict(family=fam, dataset=ds, test="skipped", n=len(d),
                                 note=f"insufficient data: {len(d)} common seed(s), need {min_n}"))
                continue
            res, wel = paired_t(d), welch_t(a.to_numpy(), b.to_numpy())
            sd = res["sd"]
            note = f"preliminary: n={res['n']} < {planned_n} planned seeds" if res["n"] < planned_n else ""
            fam_rows.append(dict(
                family=fam, dataset=ds, test="primary", n=res["n"], est=res["mean"], sd=sd,
                ci_lo=res["ci_lo"], ci_hi=res["ci_hi"], t=res["t"], df=res["df"], p_raw=res["p"],
                welch_t=wel["t"], welch_p=wel["p"], arm_a_mean=float(a.mean()), arm_b_mean=float(b.mean()),
                mde_pts=mde_paired(sd, res["n"]) if res["n"] >= 2 and not math.isnan(sd) else float("nan"),
                seeds=",".join(str(int(s)) for s in a.index), note=note,
            ))
            # the equivalence test runs for every family, not only F1, so a null
            # (F2) can be read as equivalence within the margin or as undetermined (a later comment).
            to = tost_paired(d, tost_margin)
            rows.append(dict(
                family=fam, dataset=ds, test="TOST", n=to["n"], est=res["mean"], sd=sd,
                ci_lo=to["ci_lo"], ci_hi=to["ci_hi"], p_raw=to["p"], p_holm=float("nan"),
                reject_holm=to["equivalent"], seeds=",".join(str(int(s)) for s in a.index),
                note=f"equivalence within +-{tost_margin} pts, 90% CI" + (f"; {note}" if note else ""),
            ))
        for r, ph in zip(fam_rows, holm([r["p_raw"] for r in fam_rows], m=len(datasets))):
            r["p_holm"], r["reject_holm"] = ph, bool(ph < alpha)
        rows += fam_rows
    cols = ["family", "dataset", "test", "n", "est", "sd", "ci_lo", "ci_hi", "t", "df", "p_raw", "p_holm",
            "reject_holm", "welch_t", "welch_p", "arm_a_mean", "arm_b_mean", "mde_pts", "seeds", "note"]
    out = pd.DataFrame(rows).reindex(columns=cols)
    out["_o"] = out["test"].map({"primary": 0, "TOST": 1, "skipped": 2})
    return out.sort_values(["family", "dataset", "_o"], kind="stable").drop(columns="_o").reset_index(drop=True)


# ------------------------------------------------------------ exploratory tier


def type_avg(paired: pd.DataFrame, model: str, dataset: str, value: str, variant: str = "",
             types: tuple[str, ...] = NOISE_TYPES, level: str = "L2") -> pd.Series:
    """Per-seed ``value`` (drop or retention) averaged over ``types``; seeds missing a type dropped."""
    r = _rows(paired, model=model, dataset=dataset, variant=variant, level=level, condition=list(types))
    wide = r.pivot_table(index="seed", columns="condition", values=value, aggfunc="first")
    return wide.reindex(columns=list(types)).dropna().mean(axis=1)


def retention_contrast(paired: pd.DataFrame, a: str, b: str, datasets: tuple[str, ...] = DATASETS) -> pd.DataFrame:
    """Secondary RQ1 view: per-seed retention (mean of the 4 L2 types) of model a minus model b, paired t."""
    rows = []
    for ds in datasets:
        ra, rb = _common(type_avg(paired, a, ds, "retention"), type_avg(paired, b, ds, "retention"))
        d = (ra - rb).to_numpy() * 100.0
        res = paired_t(d)
        rows.append(dict(dataset=ds, model_a=a, model_b=b, n=res["n"], ret_a=float(ra.mean()),
                         ret_b=float(rb.mean()), diff_pts=res["mean"], ci_lo=res["ci_lo"], ci_hi=res["ci_hi"],
                         p=res["p"], seeds=",".join(str(int(s)) for s in ra.index)))
    return pd.DataFrame(rows)


def matched_lr_contrast(paired: pd.DataFrame, datasets: tuple[str, ...] = DATASETS,
                        tost_margin: float = 3.0) -> pd.DataFrame:
    """Matched-lr RQ1 (N6, family-free sensitivity analysis next to F1).

    Per dataset, per seed: DINOv3-SAT at lr x1/3 (the N6 arm, ``arm == 'N6 matched lr'``, drops against
    its own x1/3 clean run) minus DINOv3-LVD's main arm (also x1/3), each averaged over the 4 L2 types.
    Rows for the drop (points) and the retention (points of % of clean), with the paired t CI and the
    Welch sensitivity p, plus the pre-registered x1 contrast (F1 arms) on the same rows for comparison.
    No Holm correction and no p-gating: exploratory by design.
    """
    v = MATCHED_LR["variant"]
    sub = paired[(paired.get("arm", pd.Series("", index=paired.index)) == "N6 matched lr") | (paired["variant"] != v)]
    rows = []
    for ds in datasets:
        for value, scale in (("drop", 1.0), ("retention", 100.0)):
            sat13 = type_avg(sub, "dinov3_sat", ds, value, variant=v) * scale
            sat1 = type_avg(paired, "dinov3_sat", ds, value) * scale
            lvd = type_avg(paired, "dinov3_lvd", ds, value) * scale
            for arm, a in (("SAT x1/3 - LVD x1/3 (N6, matched lr)", sat13), ("SAT x1 - LVD x1/3 (F1 arms)", sat1)):
                xa, xb = _common(a, lvd)
                dd = (xa - xb).to_numpy()
                pt = paired_t(dd)
                wl = welch_t(a.to_numpy(), lvd.to_numpy())
                # the same +-margin equivalence test as F1 on the matched-rate contrast (90% CI),
                # so the matched comparison can state equivalence rather than only a null.
                to = tost_paired(dd, tost_margin)
                rows.append(dict(dataset=ds, quantity=value, contrast=arm, n=pt["n"],
                                 mean_a=float(a.mean()) if len(a) else float("nan"), n_a=len(a),
                                 mean_lvd=float(lvd.mean()) if len(lvd) else float("nan"), n_lvd=len(lvd),
                                 diff=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"], p_paired=pt["p"],
                                 welch_p=wl["p"], tost_ci_lo=to["ci_lo"], tost_ci_hi=to["ci_hi"], tost_p=to["p"],
                                 tost_equivalent=to["equivalent"], tost_margin=tost_margin,
                                 seeds=",".join(str(int(x)) for x in xa.index)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ later blocks N7 (decoder) and N8 (matched rates)


def _contrast_row(a: pd.Series, b: pd.Series, margin: float, planned_n: int = 5, **ident: Any) -> dict[str, Any]:
    """Paired contrast a - b over the common index (seeds, or (model, seed) units): paired t with the 95 % interval,
    TOST within +-margin (90 % interval), MDE at the observed sd and n, Welch sensitivity. n = 0 gives a row of NaNs
    so a table keeps its rows while the cells are not run."""
    xa, xb = _common(a, b) if len(a) and len(b) else (a.iloc[0:0], b.iloc[0:0])
    d = (xa - xb).to_numpy(dtype=float)
    pt = paired_t(d)
    to = tost_paired(d, margin)
    wl = welch_t(xa.to_numpy(dtype=float), xb.to_numpy(dtype=float))
    sd = pt["sd"]
    n = int(pt["n"])
    note = "" if n >= planned_n else (f"preliminary: n={n} < {planned_n}" if n else "no runs yet")
    return dict(ident, n=n, est=pt["mean"] if n else float("nan"), sd=sd, ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"],
                t=pt["t"], df=pt["df"], p_raw=pt["p"], p_holm=float("nan"), welch_p=wl["p"],
                tost_ci_lo=to["ci_lo"], tost_ci_hi=to["ci_hi"], tost_p=to["p"], tost_equivalent=bool(to["equivalent"]),
                tost_margin=margin, mde_pts=mde_paired(sd, n) if n >= 2 and not math.isnan(sd) else float("nan"),
                mean_a=float(xa.mean()) if n else float("nan"), mean_b=float(xb.mean()) if n else float("nan"),
                seeds=",".join(str(x) for x in xa.index), note=note)


CONTRAST_COLS = ["dataset", "contrast", "model", "quantity", "n", "est", "sd", "ci_lo", "ci_hi", "t", "df", "p_raw",
                 "p_holm", "welch_p", "tost_ci_lo", "tost_ci_hi", "tost_p", "tost_equivalent", "tost_margin", "mde_pts",
                 "mean_a", "mean_b", "seeds", "note"]


def _holm_over_datasets(rows: list[dict[str, Any]], contrast: str, n_datasets: int) -> None:
    fam = [r for r in rows if r["contrast"] == contrast and r["n"] >= 2]
    for r, ph in zip(fam, holm([r["p_raw"] for r in fam], m=n_datasets)):
        r["p_holm"] = ph


def _units_over_models(paired: pd.DataFrame, models: tuple[str, ...], dataset: str, variant_a: str, variant_b: str,
                       level: str = "L2") -> tuple[pd.Series, pd.Series]:
    """Per (model, seed) unit: type-averaged drop under variant_a and variant_b, indexed by 'model/seed'."""
    aa, bb = [], []
    for m in models:
        a = type_avg_drop(paired, m, dataset, variant=variant_a, level=level)
        b = type_avg_drop(paired, m, dataset, variant=variant_b, level=level)
        a, b = _common(a, b) if len(a) and len(b) else (a.iloc[0:0], b.iloc[0:0])
        aa.append(a.rename(index=lambda s_: f"{m}/{int(s_)}"))
        bb.append(b.rename(index=lambda s_: f"{m}/{int(s_)}"))
    return pd.concat(aa) if aa else pd.Series(dtype=float), pd.concat(bb) if bb else pd.Series(dtype=float)


def decoder_contrast(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, datasets: tuple[str, ...] = DATASETS,
                     tost_margin: float = 3.0, decoders: tuple[tuple[str, str, str, str], ...] = DECODERS,
                     pairs: tuple[tuple[str, str, str, str], ...] = DECODER_PAIRS, planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """H5, decoder invariance (blocks N7 SegFormer, N9 Mask2Former-lite, N10 SAM-lite; later): the L2 drop
    with a second head minus the drop with the UNet head, each noisy run paired with the clean run of its own head and
    seed, averaged over the four L2 types. One set of rows per head in ``decoders`` (constants.DECODERS); the SegFormer
    rows keep the original contrast names, the other heads carry their label in brackets / in place of "SegFormer":
      'H5 decoder[ [label]]'          pooled over the five core models, units = (model, seed), Holm over the two
                                     datasets within the head, TOST
      'H5 decoder[ [label]] <model>'  the same per model (seeds as units, no Holm)
      'N6 under <label>'  SAT x1/3 - LVD x1/3 under the head (the block's matched-rate arm vs the LVD re-grid)
      'F1 under <label>'  SAT x1 - LVD x1/3 under the head
      'RQ1 at x1 under <label>'  SAT x1 - LVD x1 under the head (the block's LVD matched-rate arm, 'decoder=X;lr_mult=1')
      'F2 under <label>'  mean(DOFA-L, TerraMind-L) - ResNet-50 under the head
      'type ranking <label> <type>'  mean L2 drop over models and seeds per type, with its rank
      'mean drop <head>', 'clean <head>'  mean L2 drop (points) and clean mIoU (points) over models and seeds 1..``planned``
                                          per head (head = UNet once, then every label): the UNet reference on the seeds
                                          the decoder blocks run, not the 8 seeds N5 / N13 give the A1 cells on burn_scars
      '<pair name>'  for each head pair of ``pairs`` (constants.DECODER_PAIRS, both heads in ``decoders``): the L2 drop with
                     head a minus the drop with head b, units = (model, seed), Holm over the datasets, TOST (N11 - N9 the
                     full Mask2Former against the lite head, N15 - N10 SAM's pretrained decoder against SAM-lite)
    The heads are N7 SegFormer, N9 Mask2Former-lite, N10 SAM-lite, N11 the full Mask2Former and N15 SAM pretrained.
    Every row has the CONTRAST_COLS plus ``decoder`` (the impl, '' for the UNet rows); n = 0 while a block has not run."""
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        rn = _planned(_rows(paired, dataset=ds, model=list(models), variant="", level="L2", condition=list(NOISE_TYPES)), planned)
        rc = _planned(_rows(paired, dataset=ds, model=list(models), variant="", condition="clean"), planned)
        rows.append(dict(dataset=ds, contrast="mean drop UNet", model="all", quantity="drop", decoder="",
                         n=int(rn["drop"].notna().sum()), est=float(rn["drop"].mean()) if len(rn) else float("nan")))
        rows.append(dict(dataset=ds, contrast="clean UNet", model="all", quantity="miou", decoder="",
                         n=len(rc), est=float(rc["miou"].mean() * 100.0) if len(rc) else float("nan")))
    for impl, _block, _sfx, label in decoders:
        dv = f"decoder={impl}"
        h5 = "H5 decoder" if label == "SegFormer" else f"H5 decoder [{label}]"
        for ds in datasets:
            a, b = _units_over_models(paired, models, ds, dv, "")
            rows.append(_contrast_row(a, b, tost_margin, dataset=ds, contrast=h5, model="all", quantity="drop", decoder=impl))
            for m in models:
                rows.append(_contrast_row(type_avg_drop(paired, m, ds, variant=dv), type_avg_drop(paired, m, ds),
                                          tost_margin, dataset=ds, contrast=f"{h5} {m}", model=m, quantity="drop", decoder=impl))
            sat13 = type_avg_drop(paired, "dinov3_sat", ds, variant=f"{dv};lr_mult=0.3333")
            sat1 = type_avg_drop(paired, "dinov3_sat", ds, variant=dv)
            lvd13 = type_avg_drop(paired, "dinov3_lvd", ds, variant=dv)
            rows.append(_contrast_row(sat13, lvd13, tost_margin, dataset=ds, contrast=f"N6 under {label}", model="dinov3_sat-dinov3_lvd",
                                      quantity="drop", decoder=impl))
            rows.append(_contrast_row(sat1, lvd13, tost_margin, dataset=ds, contrast=f"F1 under {label}", model="dinov3_sat-dinov3_lvd",
                                      quantity="drop", decoder=impl))
            lvd1 = type_avg_drop(paired, "dinov3_lvd", ds, variant=f"{dv};lr_mult=1")
            rows.append(_contrast_row(sat1, lvd1, tost_margin, dataset=ds, contrast=f"RQ1 at x1 under {label}",
                                      model="dinov3_sat-dinov3_lvd", quantity="drop", decoder=impl))
            gfm = [type_avg_drop(paired, m, ds, variant=dv) for m in GFMS_F2]
            gfm = _mean_across(gfm) if all(len(g) for g in gfm) else pd.Series(dtype=float)
            rows.append(_contrast_row(gfm, type_avg_drop(paired, "resnet50", ds, variant=dv), tost_margin,
                                      dataset=ds, contrast=f"F2 under {label}", model="gfm-resnet50", quantity="drop", decoder=impl))
            # descriptive rows: type ranking and the per-head means
            r = _planned(_rows(paired, dataset=ds, model=list(models), variant=dv, level="L2", condition=list(NOISE_TYPES)), planned)
            means = r.groupby("condition")["drop"].mean().reindex(list(NOISE_TYPES)) if len(r) else pd.Series(index=list(NOISE_TYPES), dtype=float)
            ranks = means.rank(ascending=False, method="first")
            for t in NOISE_TYPES:
                rows.append(dict(dataset=ds, contrast=f"type ranking {label} {t}", model="all", quantity="drop", decoder=impl,
                                 n=int(r[r.condition == t]["drop"].notna().sum()) if len(r) else 0, est=float(means[t]),
                                 mean_a=float(ranks[t]) if pd.notna(means[t]) else float("nan"), note="rank in mean_a"))
            rc = _planned(_rows(paired, dataset=ds, model=list(models), variant=dv, condition="clean"), planned)
            rows.append(dict(dataset=ds, contrast=f"mean drop {label}", model="all", quantity="drop", decoder=impl,
                             n=int(r["drop"].notna().sum()), est=float(r["drop"].mean()) if len(r) else float("nan")))
            rows.append(dict(dataset=ds, contrast=f"clean {label}", model="all", quantity="miou", decoder=impl,
                             n=len(rc), est=float(rc["miou"].mean() * 100.0) if len(rc) else float("nan")))
        _holm_over_datasets(rows, h5, len(datasets))
    heads = {impl for impl, *_ in decoders}
    for impl_a, impl_b, _stem, name in pairs:
        if impl_a not in heads or impl_b not in heads:
            continue
        for ds in datasets:
            a, b = _units_over_models(paired, models, ds, f"decoder={impl_a}", f"decoder={impl_b}")
            rows.append(_contrast_row(a, b, tost_margin, dataset=ds, contrast=name, model="all", quantity="drop", decoder=impl_a))
        _holm_over_datasets(rows, name, len(datasets))
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS + ["decoder"])


def rate_arm(paired: pd.DataFrame, model: str, dataset: str, variant: str, types: tuple[str, ...] = NOISE_TYPES,
             level: str = "L2", planned: int | None = None) -> pd.DataFrame:
    """Per seed of a learning-rate arm (model, dataset, variant): clean mIoU (points), the type-averaged L2 drop
    (points) and retention (fraction), every noisy run re-paired with the clean run of the SAME variant and seed from
    the run table (so a cell that reuses a run of another block, e.g. the LVD x1 N2 cells, is paired like the rest of
    its arm whatever its paired.csv baseline). Seeds missing the clean run or any type are dropped; ``planned`` keeps
    seeds 1..planned only (None: every seed)."""
    clean = _rows(paired, model=model, dataset=dataset, variant=variant, condition="clean").set_index("seed")["miou"]
    noisy = _rows(paired, model=model, dataset=dataset, variant=variant, level=level, condition=list(types))
    wide = noisy.pivot_table(index="seed", columns="condition", values="miou", aggfunc="first").reindex(columns=list(types)).dropna()
    seeds = sorted(s for s in set(wide.index) & set(clean.index) if planned is None or int(s) <= planned)
    wide, c = wide.loc[seeds], clean.loc[seeds]
    drop = (c.to_numpy()[:, None] - wide.to_numpy()) * 100.0
    ret = wide.to_numpy() / c.to_numpy()[:, None]
    return pd.DataFrame({"clean": c.to_numpy() * 100.0, "drop": drop.mean(axis=1), "retention": ret.mean(axis=1)}, index=pd.Index(seeds, name="seed"))


def matched_rate_all(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, datasets: tuple[str, ...] = DATASETS,
                     tost_margin: float = 3.0, rate_variant: dict[str, dict[str, str]] | None = None,
                     planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """H6, matched learning rates for every core model (block N8 with N6 and the A1 / N2 arms, later).
    Rates: 'One' = x1 and 'Third' = x1/3 of the GB-2 rate, variant per model from constants.RATE_VARIANT (the LVD x1/3
    arm is its main arm, the SAT x1 arm is its main arm). Rows per dataset:
      'arm'                 per model and rate: mean clean mIoU (mean_a), mean drop (est), mean retention in % (mean_b), n
      'rate diff <model>'   drop at x1/3 - drop at x1, paired over seeds, TOST
      'best rate <model>'   the rate with the smaller mean drop over the seeds both rates have (the sign of 'rate diff'),
                            est = that rate's mean drop over those seeds
      'F2 at x1/3'          mean(DOFA-L, TerraMind-L) - ResNet-50, every model at x1/3 (H6), Holm over datasets, TOST, MDE
      'F2 at x1'            the same at x1 (the pre-registered rates for these three models)
      'RQ1 at x1'           SAT x1 - LVD x1, TOST
      'RQ1 at x1/3'         SAT x1/3 - LVD x1/3 (the N6 contrast, re-paired here the same way)
    Every arm is restricted to seeds 1..``planned``: N8 and N6 run seeds 1-5, while the main-rate arm of DOFA-L,
    TerraMind-L and ResNet-50 (and both DINOv3 models) has seeds 6-8 on burn_scars since N5 / N13, so the side-by-side
    arm rows, 'F2 at x1' next to 'F2 at x1/3' and the best rate compare the same seeds (the 8-seed F2 is run_families').
    n = 0 while the arm is not run."""
    from .constants import RATE_VARIANT

    rv = rate_variant or RATE_VARIANT
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        arms = {(m, r): rate_arm(paired, m, ds, rv[r][m], planned=planned) for m in models for r in ("One", "Third")}
        for (m, r), a in arms.items():
            rows.append(dict(dataset=ds, contrast="arm", model=m, quantity=r, n=len(a),
                             est=float(a["drop"].mean()) if len(a) else float("nan"),
                             mean_a=float(a["clean"].mean()) if len(a) else float("nan"),
                             mean_b=float(a["retention"].mean() * 100.0) if len(a) else float("nan"),
                             seeds=",".join(str(x) for x in a.index), note=rv[r][m] or "main arm"))
        for m in models:
            one, third = arms[(m, "One")]["drop"], arms[(m, "Third")]["drop"]
            diff = _contrast_row(third, one, tost_margin, dataset=ds, contrast=f"rate diff {m}", model=m, quantity="drop")
            rows.append(diff)
            if diff["n"]:   # seed-matched: the means over the seeds both rates have (mean_a = x1/3, mean_b = x1)
                best = "Third" if diff["mean_a"] < diff["mean_b"] else "One"
                rows.append(dict(dataset=ds, contrast=f"best rate {m}", model=m, quantity=best, n=diff["n"],
                                 est=float(min(diff["mean_a"], diff["mean_b"])), seeds=diff["seeds"], note=best))
            else:
                rows.append(dict(dataset=ds, contrast=f"best rate {m}", model=m, quantity="", n=0, est=float("nan"), note="no runs yet"))
        for r, label in (("Third", "F2 at x1/3"), ("One", "F2 at x1")):
            g = [arms[(m, r)]["drop"] for m in GFMS_F2]
            gfm = _mean_across(g) if all(len(x) for x in g) else pd.Series(dtype=float)
            rows.append(_contrast_row(gfm, arms[("resnet50", r)]["drop"], tost_margin, dataset=ds, contrast=label,
                                      model="gfm-resnet50", quantity="drop"))
        for r, label in (("One", "RQ1 at x1"), ("Third", "RQ1 at x1/3")):
            rows.append(_contrast_row(arms[("dinov3_sat", r)]["drop"], arms[("dinov3_lvd", r)]["drop"], tost_margin,
                                      dataset=ds, contrast=label, model="dinov3_sat-dinov3_lvd", quantity="drop"))
    for c in ("F2 at x1/3", "F2 at x1", "RQ1 at x1", "RQ1 at x1/3"):
        _holm_over_datasets(rows, c, len(datasets))
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


# ------------------------------------------------------------ N12, N13, N14 and the D blocks


def _mean_row(a: pd.Series, margin: float, **ident: Any) -> dict[str, Any]:
    """Mean of ``a`` (per-seed or per-unit values) with its 95 % t interval, as a CONTRAST_COLS row (a against 0)."""
    return _contrast_row(a, a * 0.0, margin, **ident)


def _units(paired: pd.DataFrame, models: tuple[str, ...], dataset: str, variant: str = "", level: str = "L2",
           types: tuple[str, ...] = NOISE_TYPES) -> pd.Series:
    """Type-averaged drop per (model, seed) unit, indexed 'model/seed' (seeds missing a type dropped)."""
    parts = [type_avg_drop(paired, m, dataset, variant=variant, level=level, types=types).rename(index=lambda s_, m=m: f"{m}/{int(s_)}")
             for m in models]
    parts = [x for x in parts if len(x)]
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def _type_rank_rows(paired: pd.DataFrame, models: tuple[str, ...], dataset: str, label: str, variant: str = "",
                    level: str = "L2", **extra: Any) -> list[dict[str, Any]]:
    """'type ranking <label> <type>': mean drop over models and seeds per type, rank 1 = largest drop in mean_a."""
    r = _rows(paired, dataset=dataset, model=list(models), variant=variant, level=level, condition=list(NOISE_TYPES))
    means = r.groupby("condition")["drop"].mean().reindex(list(NOISE_TYPES)) if len(r) else pd.Series(index=list(NOISE_TYPES), dtype=float)
    ranks = means.rank(ascending=False, method="first")
    return [dict(dataset=dataset, contrast=f"type ranking {label} {t}".replace("  ", " "), model="all", quantity="drop",
                 n=int(r[r.condition == t]["drop"].notna().sum()) if len(r) else 0, est=float(means[t]),
                 mean_a=float(ranks[t]) if pd.notna(means[t]) else float("nan"), note="rank in mean_a", **extra)
            for t in NOISE_TYPES]


def lr_level_contrast(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, datasets: tuple[str, ...] = DATASETS,
                      tost_margin: float = 3.0, level: str = LR_LEVEL, planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """N12, the realistic level LR on the core datasets. Every noisy run is paired with the clean run of its own
    rate and seed (aggregate.paired_table: the main-rate runs with the A1 clean runs, the matched-rate arm 'N12 matched lr'
    with the N1 / N6 x1/3 and the A1 / N8 x1 clean runs). Rows per dataset:
      'LR drop <type>'    per model, mean drop at LR with its t interval over seeds
      'LR mean drop'      per model and over models ('all', units (model, seed)): drop averaged over the four types
      'L1 mean drop', 'L2 mean drop'   the same at L1 and L2 on the seeds of the
                                       model's LR arm (pooled: its (model, seed) units), or seeds 1..``planned`` while
                                       N12 has not run (ref_seeds; A1 has seeds 6-8 on burn_scars since N5 / N13)
      'LR - L2', 'LR - L1'  drop at LR minus the drop at L2 / L1, units (model, seed), TOST
      'type ranking LR <type>', 'type ranking L2 ref <type>'   mean drop per type over models and seeds at LR, and at L2
                          on seeds 1..``planned`` (the reference ranking of H9); mean_a = rank
      'N6 at LR'          SAT x1/3 - LVD x1/3 (the N12 matched arm against LVD's main arm), seeds, Holm over datasets
      'RQ1 at x1 at LR'   SAT x1 - LVD x1 (LVD's matched arm)
      'F1 at LR'          SAT x1 - LVD x1/3 (the F1 arms)
      'F2 at LR'          mean(DOFA-L, TerraMind-L) - ResNet-50
    n = 0 while N12 has not run."""
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        for m in models:
            for t in NOISE_TYPES:
                r = _rows(paired, model=m, dataset=ds, variant="", level=level, condition=t).set_index("seed")["drop"].dropna()
                rows.append(_mean_row(r, tost_margin, dataset=ds, contrast=f"LR drop {t}", model=m, quantity="drop"))
            lr_m = type_avg_drop(paired, m, ds, level=level)
            on = ref_seeds([lr_m], planned)
            for lv, name in ((level, "LR mean drop"), ("L1", "L1 mean drop"), ("L2", "L2 mean drop")):
                x = lr_m if lv == level else _on(type_avg_drop(paired, m, ds, level=lv), on)
                rows.append(_mean_row(x, tost_margin, dataset=ds, contrast=name, model=m, quantity="drop"))
        lr_u = _units(paired, models, ds, level=level)
        for lv, name in ((level, "LR mean drop"), ("L1", "L1 mean drop"), ("L2", "L2 mean drop")):
            u = lr_u if lv == level else _units(paired, models, ds, level=lv)
            if lv != level:
                u = u[u.index.isin(lr_u.index)] if len(lr_u) else _units(_planned(paired, planned), models, ds, level=lv)
            rows.append(_mean_row(u, tost_margin, dataset=ds, contrast=name, model="all", quantity="drop"))
        for ref in ("L2", "L1"):
            rows.append(_contrast_row(lr_u, _units(paired, models, ds, level=ref), tost_margin, dataset=ds,
                                      contrast=f"LR - {ref}", model="all", quantity="drop"))
        rows += _type_rank_rows(paired, models, ds, "LR", level=level)
        # (H9, the type ranking at LR against the ranking at L2): the L2 ranking on the planned seeds, the seeds N12 runs
        rows += _type_rank_rows(_planned(paired, planned), models, ds, "L2 ref", level="L2")
        sat = {v: type_avg_drop(paired, "dinov3_sat", ds, variant=v, level=level) for v in ("", "lr_mult=0.3333")}
        lvd = {v: type_avg_drop(paired, "dinov3_lvd", ds, variant=v, level=level) for v in ("", "lr_mult=1")}
        for name, a, b in (("N6 at LR", sat["lr_mult=0.3333"], lvd[""]), ("RQ1 at x1 at LR", sat[""], lvd["lr_mult=1"]),
                           ("F1 at LR", sat[""], lvd[""])):
            rows.append(_contrast_row(a, b, tost_margin, dataset=ds, contrast=name, model="dinov3_sat-dinov3_lvd", quantity="drop"))
        g = [type_avg_drop(paired, m, ds, level=level) for m in GFMS_F2]
        gfm = _mean_across(g) if all(len(x) for x in g) else pd.Series(dtype=float)
        rows.append(_contrast_row(gfm, type_avg_drop(paired, "resnet50", ds, level=level), tost_margin, dataset=ds,
                                  contrast="F2 at LR", model="gfm-resnet50", quantity="drop"))
    for c in ("N6 at LR", "RQ1 at x1 at LR", "F1 at LR", "F2 at LR", "LR - L2", "LR - L1"):
        _holm_over_datasets(rows, c, len(datasets))
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


def seed_extension(paired: pd.DataFrame, datasets: tuple[str, ...] = DATASETS, tost_margin: float = 3.0,
                   planned: int = 5, extension: dict[str, tuple[tuple[str, ...], str | None]] | None = None) -> pd.DataFrame:
    """N5 / N13 seed extension: seeds 6-8 of the DINOv3 pair (N5, both datasets) and of DOFA-L, TerraMind-L and
    ResNet-50 (N13, burn_scars) are main-grid runs (variant ''), so F1 and F2 (stats.run_families) run on every seed
    present. Rows per dataset: 'seeds' per core model (n = seeds with all four L2 types, ``seeds`` = which, note = the
    extension block that adds seeds above ``planned``), and 'F1 seeds 1-5' / 'F1 all seeds' / 'F2 seeds 1-5' / 'F2 all
    seeds' (the pre-registered 5-seed look next to the extended one; paired t, TOST, MDE at the observed n)."""
    ext = extension or SEED_EXTENSION
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        for m in CORE_MODELS:
            s = type_avg_drop(paired, m, ds)
            blk = [b for b, (ms, d) in ext.items() if m in ms and d in (None, ds)]
            rows.append(dict(dataset=ds, contrast="seeds", model=m, quantity="seeds", n=len(s),
                             seeds=",".join(str(int(x)) for x in s.index),
                             note=(f"seeds above {planned} from {','.join(blk)}" if blk and (s.index > planned).any() else
                                   (f"{','.join(blk)} not run yet" if blk else ""))))
        for fam in ("F1", "F2"):
            try:
                a, b = family_arms(paired, fam, ds, {})
            except (KeyError, ValueError, ZeroDivisionError):
                a = b = pd.Series(dtype=float)
            for name, keep in ((f"{fam} seeds 1-{planned}", lambda x: x[x.index <= planned]), (f"{fam} all seeds", lambda x: x)):
                rows.append(_contrast_row(keep(a), keep(b), tost_margin, planned_n=planned, dataset=ds, contrast=name,
                                          model="dinov3_sat-dinov3_lvd" if fam == "F1" else "gfm-resnet50", quantity="drop"))
    for fam in ("F1", "F2"):   # Holm over the datasets within each look, as the family test has it
        for name in (f"{fam} seeds 1-{planned}", f"{fam} all seeds"):
            _holm_over_datasets(rows, name, len(datasets))
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


def mitigation_contrast(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, datasets: tuple[str, ...] = DATASETS,
                        tost_margin: float = 3.0, losses: tuple[tuple[str, str, str], ...] = MITIGATION_LOSSES,
                        planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """N14, the noisy-label mitigation losses against cross-entropy, seed-matched. A loss arm (variant
    'loss=<loss>', its noisy runs paired with the clean run of the same loss and seed) is compared with the A1
    cross-entropy runs (variant '') of the same model and seed. Rows per dataset:
      'arm ce'                  per model: the cross-entropy reference (the A1 cells) on the seeds the model's loss arms
                                have run (their union), or seeds 1..``planned`` while none has (ref_seeds): mean L2
                                drop (est), clean mIoU in points (mean_a), seeds (the cross-entropy row; A1 has
                                seeds 6-8 on burn_scars since N5 / N13)
    and per dataset and loss:
      'arm <loss>'              per model: mean L2 drop (est), clean mIoU in points (mean_a), seeds
      'mitigation <loss> <model>'  drop with the loss minus drop with cross-entropy, type-averaged at L2, paired by seed
      'mitigation <loss>'          the same pooled over the models, units (model, seed), Holm over datasets, TOST, MDE
      'mitigation <loss> <type>'   per L2 type, units (model, seed)
      'clean cost <loss>'          clean mIoU with the loss minus clean mIoU with cross-entropy (points), units (model, seed)
    A negative mitigation estimate means the loss reduces the drop. n = 0 while N14 has not run."""
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        for m in models:
            on = ref_seeds([type_avg_drop(paired, m, ds, variant=f"loss={lo}") for lo, _s, _l in losses], planned)
            a = _on(type_avg_drop(paired, m, ds), on)
            c = _on(_rows(paired, model=m, dataset=ds, variant="", condition="clean"), on).set_index("seed")["miou"] * 100.0
            rows.append(dict(dataset=ds, contrast="arm ce", model=m, quantity="drop", n=len(a),
                             est=float(a.mean()) if len(a) else float("nan"),
                             mean_a=float(c.mean()) if len(c) else float("nan"), seeds=",".join(str(int(x)) for x in a.index),
                             note="cross-entropy (main grid) on the seeds of the loss arms"))
        rows.append(_arm_mean_row(rows, ds, "arm ce", models))
    for loss, _stem, _label in losses:
        lv = f"loss={loss}"
        name = f"mitigation {loss}"
        for ds in datasets:
            for m in models:
                a = type_avg_drop(paired, m, ds, variant=lv)
                c = _rows(paired, model=m, dataset=ds, variant=lv, condition="clean").set_index("seed")["miou"] * 100.0
                rows.append(dict(dataset=ds, contrast=f"arm {loss}", model=m, quantity="drop", n=len(a),
                                 est=float(a.mean()) if len(a) else float("nan"),
                                 mean_a=float(c.mean()) if len(c) else float("nan"), seeds=",".join(str(int(x)) for x in a.index),
                                 note=lv))
                rows.append(_contrast_row(a, type_avg_drop(paired, m, ds), tost_margin, dataset=ds, contrast=f"{name} {m}",
                                          model=m, quantity="drop"))
            rows.append(_arm_mean_row(rows, ds, f"arm {loss}", models))
            a, b = _units_over_models(paired, models, ds, lv, "")
            rows.append(_contrast_row(a, b, tost_margin, dataset=ds, contrast=name, model="all", quantity="drop"))
            for t in NOISE_TYPES:
                a, b = _units_over_models_types(paired, models, ds, lv, "", (t,))
                rows.append(_contrast_row(a, b, tost_margin, dataset=ds, contrast=f"{name} {t}", model="all", quantity="drop"))
            ca, cb = [], []
            for m in models:
                x = _rows(paired, model=m, dataset=ds, variant=lv, condition="clean").set_index("seed")["miou"] * 100.0
                y = _rows(paired, model=m, dataset=ds, variant="", condition="clean").set_index("seed")["miou"] * 100.0
                x, y = _common(x, y) if len(x) and len(y) else (x.iloc[0:0], y.iloc[0:0])
                ca.append(x.rename(index=lambda s_, m=m: f"{m}/{int(s_)}"))
                cb.append(y.rename(index=lambda s_, m=m: f"{m}/{int(s_)}"))
            rows.append(_contrast_row(pd.concat(ca), pd.concat(cb), tost_margin, dataset=ds, contrast=f"clean cost {loss}",
                                      model="all", quantity="miou"))
        _holm_over_datasets(rows, name, len(datasets))
        for m in models:   # the per-model contrasts carry a Holm p over the datasets too
            _holm_over_datasets(rows, f"{name} {m}", len(datasets))
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


def _arm_mean_row(rows: list[dict[str, Any]], dataset: str, contrast: str, models: tuple[str, ...]) -> dict[str, Any]:
    """Model-equal mean of the per-model 'arm' rows of (dataset, contrast): est = mean over the models of the per-model
    mean drop, mean_a = the same for the clean mIoU, n = models with a value (model 'all'). The mean row of the mitigation table;
    NaN until every model of ``models`` has run, so a mean over fewer models never passes for the mean over all."""
    per = [r for r in rows if r["dataset"] == dataset and r["contrast"] == contrast and r.get("model") in models and r["n"] > 0]
    full = len(per) == len(models)
    return dict(dataset=dataset, contrast=contrast, model="all", quantity="drop", n=len(per) if full else 0,
                est=float(np.mean([r["est"] for r in per])) if full else float("nan"),
                mean_a=float(np.mean([r["mean_a"] for r in per])) if full else float("nan"),
                seeds="", note=f"mean over {len(models)} models of the per-model means")


def _units_over_models_types(paired: pd.DataFrame, models: tuple[str, ...], dataset: str, variant_a: str, variant_b: str,
                             types: tuple[str, ...], level: str = "L2") -> tuple[pd.Series, pd.Series]:
    """_units_over_models restricted to ``types`` (one type: that type's drop per (model, seed))."""
    aa, bb = [], []
    for m in models:
        a = type_avg_drop(paired, m, dataset, variant=variant_a, level=level, types=types)
        b = type_avg_drop(paired, m, dataset, variant=variant_b, level=level, types=types)
        a, b = _common(a, b) if len(a) and len(b) else (a.iloc[0:0], b.iloc[0:0])
        aa.append(a.rename(index=lambda s_, m=m: f"{m}/{int(s_)}"))
        bb.append(b.rename(index=lambda s_, m=m: f"{m}/{int(s_)}"))
    return pd.concat(aa), pd.concat(bb)


def matched_synthetic_cell(dataset: str, real: str, calib_dir: Path | None) -> tuple[str, str, str]:
    """(type, level, note) of the synthetic cell a real pair is compared with in H7: the type constants.REAL_MATCHED_TYPE
    at the calibrated level (L1 / L2) whose label-mIoU target is nearest to the measured label mIoU of the real pair
    (configs/noise/real_<dataset>_<pair>.json 'label_miou', calibration_<dataset>.json 'targets'). Without the two files
    the cell is the L2 one and the note says so. The four types of a level share one label-mIoU target, so the type is a
    design choice ('the coarse arm nearest to it'), the level is read from the data."""
    typ, level = REAL_MATCHED_TYPE, "L2"
    if calib_dir is None:
        return typ, level, "matched cell L2 by default (no calibration directory)"
    rf, cf = Path(calib_dir) / f"real_{dataset}_{real}.json", Path(calib_dir) / f"calibration_{dataset}.json"
    if not (rf.exists() and cf.exists()):
        return typ, level, f"matched cell L2 by default ({rf.name} or {cf.name} missing)"
    miou = float(json.loads(rf.read_text())["label_miou"])
    targets = {k: float(v) for k, v in (json.loads(cf.read_text()).get("targets") or {}).items() if k in ("L1", "L2")}
    if targets:
        level = min(sorted(targets), key=lambda k: abs(targets[k] - miou))
    return typ, level, (f"matched cell {typ} {level} (target label mIoU {targets.get(level, float('nan')):.2f}, "
                        f"real label mIoU {miou:.3f})")


def extension_contrasts(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, tost_margin: float = 3.0,
                        ext: tuple[tuple[str, str, str, str, str | None], ...] = EXT_DATASETS,
                        calib_dir: Path | None = Path("configs/noise")) -> pd.DataFrame:
    """D1..D7, one extension dataset each, every noisy run paired with the clean run of its own sub-block
    (aggregate.paired_table: LVD's main arm is the grid's x1/3 d_regrid_lr, the mlr sub-block is '<block> matched lr',
    the dec sub-block pairs within its head, the REAL arm with the main clean run or, on a d_realcov dataset, with the
    realcov clean run of the same tiles). Rows per dataset (``dataset`` = the dataset name):
      'clean' / 'mean drop'   per model and over models ('all'): clean mIoU (points) and the L2 drop averaged over the
                              four types, with t intervals (units seeds, or (model, seed) pooled)
      'type ranking <type>'   at L2 over the models
      'F1'  SAT - LVD,  'F2'  mean(DOFA-L, TerraMind-L) - ResNet-50,  'N6'  SAT x1/3 (mlr) - LVD x1/3 (core),
      'RQ1 at x1'  SAT x1 - LVD x1 (mlr),  'H5 decoder [<label>]'  head minus UNet over the DINOv3 pair, units (model,
      seed), one per D head,  'H5'  the three heads' mean drop minus the UNet drop per (model, seed)
      'real drop'  (real-pair datasets) per model and pooled: drop under the real labels (level REAL), note = its
                   baseline variant
      'matched drop'  per model and pooled: drop of the matched synthetic cell (matched_synthetic_cell; quantity =
                   '<type> <level>')
      'real - matched'  H7: real drop minus matched synthetic drop, units (model, seed), mean_a = real,
                   mean_b = matched, quantity = '<type> <level>' of the matched cell, with TOST and the MDE
    F1 / F2 / N6 / RQ1 at x1 / H5 / real drop / real - matched carry Holm over the extension datasets that test them,
    TOST and the MDE.
    n = 0 for a dataset or arm that has not run."""
    rows: list[dict[str, Any]] = []
    labels = {impl: label for impl, _b, _s, label in DECODERS}
    for block, ds, _tok, _label, real in ext:
        def add(row: dict[str, Any], note: str = "") -> None:
            rows.append(dict(row, note="; ".join(x for x in (note or block, row.get("note") or "") if x)))
        for m in models:
            c = _rows(paired, model=m, dataset=ds, variant="", condition="clean").set_index("seed")["miou"] * 100.0
            add(_mean_row(c, tost_margin, dataset=ds, contrast="clean", model=m, quantity="miou"))
            add(_mean_row(type_avg_drop(paired, m, ds), tost_margin, dataset=ds, contrast="mean drop", model=m, quantity="drop"))
        call = _rows(paired, model=list(models), dataset=ds, variant="", condition="clean")
        add(_mean_row(pd.Series(call["miou"].to_numpy() * 100.0, index=[f"{a}/{b}" for a, b in zip(call.model, call.seed)]),
                      tost_margin, dataset=ds, contrast="clean", model="all", quantity="miou"))
        add(_mean_row(_units(paired, models, ds), tost_margin, dataset=ds, contrast="mean drop", model="all", quantity="drop"))
        for r in _type_rank_rows(paired, models, ds, ""):
            add(r)
        sat, lvd = type_avg_drop(paired, "dinov3_sat", ds), type_avg_drop(paired, "dinov3_lvd", ds)
        g = [type_avg_drop(paired, m, ds) for m in GFMS_F2]
        gfm = _mean_across(g) if all(len(x) for x in g) else pd.Series(dtype=float)
        for name, a, b, mod in (("F1", sat, lvd, "dinov3_sat-dinov3_lvd"),
                                ("F2", gfm, type_avg_drop(paired, "resnet50", ds), "gfm-resnet50"),
                                ("N6", type_avg_drop(paired, "dinov3_sat", ds, variant="lr_mult=0.3333"), lvd, "dinov3_sat-dinov3_lvd"),
                                ("RQ1 at x1", sat, type_avg_drop(paired, "dinov3_lvd", ds, variant="lr_mult=1"), "dinov3_sat-dinov3_lvd")):
            add(_contrast_row(a, b, tost_margin, dataset=ds, contrast=name, model=mod, quantity="drop"))
        heads_a = []
        for impl in D_DECODERS:
            a, b = _units_over_models(paired, D_DECODER_MODELS, ds, f"decoder={impl}", "")
            add(_contrast_row(a, b, tost_margin, dataset=ds, contrast=f"H5 decoder [{labels.get(impl, impl)}]", model="all",
                              quantity="drop"))
            heads_a.append(_units(paired, D_DECODER_MODELS, ds, variant=f"decoder={impl}"))
        unet = _units(paired, D_DECODER_MODELS, ds)
        mean_heads = _mean_across(heads_a) if all(len(x) for x in heads_a) else pd.Series(dtype=float)
        add(_contrast_row(mean_heads, unet, tost_margin, dataset=ds, contrast="H5", model="all", quantity="drop"))
        if real:
            rr = paired[(paired.dataset == ds) & (paired.level == REAL_LEVEL) & (paired.condition == real)
                        & paired.model.isin(list(models))]
            bv = ",".join(sorted({str(v) or "main" for v in rr["baseline_variant"].dropna()})) if len(rr) else ""
            for m in models:
                x = rr[rr.model == m].set_index("seed")["drop"].dropna()
                add(_mean_row(x, tost_margin, dataset=ds, contrast="real drop", model=m, quantity="drop"),
                    f"{block} baseline {bv}" if bv else block)
            x = rr.dropna(subset=["drop"])
            real_units = pd.Series(x["drop"].to_numpy(dtype=float), index=[f"{a}/{int(b)}" for a, b in zip(x.model, x.seed)])
            add(_mean_row(real_units, tost_margin, dataset=ds, contrast="real drop", model="all", quantity="drop"),
                f"{block} baseline {bv}" if bv else block)
            # H7: the matched synthetic cell of the same model and seed (main arm, variant '')
            mtype, mlevel, mnote = matched_synthetic_cell(ds, real, calib_dir)
            mm = _rows(paired, dataset=ds, model=list(models), variant="", condition=mtype, level=mlevel).dropna(subset=["drop"])
            cell = f"{mtype} {mlevel}"
            for m in models:
                y = mm[mm.model == m].set_index("seed")["drop"].astype(float)
                add(_mean_row(y, tost_margin, dataset=ds, contrast="matched drop", model=m, quantity=cell), f"{block}; {mnote}")
            match_units = pd.Series(mm["drop"].to_numpy(dtype=float), index=[f"{a}/{int(b)}" for a, b in zip(mm.model, mm.seed)])
            add(_mean_row(match_units, tost_margin, dataset=ds, contrast="matched drop", model="all", quantity=cell), f"{block}; {mnote}")
            add(_contrast_row(real_units, match_units, tost_margin, dataset=ds, contrast="real - matched", model="all",
                              quantity=cell), f"{block}; {mnote}" + (f"; real baseline {bv}" if bv else ""))
    for c in ("F1", "F2", "N6", "RQ1 at x1", "H5", "real drop", "real - matched"):
        fam = [r for r in rows if r["contrast"] == c and r.get("model") in ("all", "dinov3_sat-dinov3_lvd", "gfm-resnet50")]
        for r, ph in zip([r for r in fam if r["n"] >= 2], holm([r["p_raw"] for r in fam if r["n"] >= 2], m=len(ext))):
            r["p_holm"] = ph
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


def extra_contrasts(paired: pd.DataFrame, worst: dict[str, str], margin: float = 3.0) -> pd.DataFrame:
    """Further contrasts from the existing runs.

    F1 on seeds 1 to 5 only and its exact sign-flip p over all seeds; the N6 contrast's 90 % interval and
    TOST at +-``margin``; type-averaged L2 drop contrasts Prithvi - TerraMind-L, DOFA-L - ResNet-50 and
    TerraMind-L - ResNet-50; frozen minus fine-tuned noisy mIoU (points) at the selected L2 type per F3
    model. Exploratory: paired t over common seeds, no Holm.
    """
    rows: list[dict[str, Any]] = []

    def add(name: str, ds: str, a: pd.Series, b: pd.Series, **extra: Any) -> np.ndarray:
        xa, xb = _common(a, b)
        d = (xa - xb).to_numpy()
        pt = paired_t(d)
        rows.append(dict(contrast=name, dataset=ds, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"],
                         p=pt["p"], seeds=",".join(str(int(x)) for x in xa.index), **extra))
        return d

    v = MATCHED_LR["variant"]
    sub = paired[(paired.get("arm", pd.Series("", index=paired.index)) == "N6 matched lr") | (paired["variant"] != v)]
    try:
        sv: str | None = _subset_variant(paired)
    except ValueError:   # no 25 %-clean arm (A4) in the table: 'F4 at L1' gets an n = 0 row instead of failing
        sv = None
    for ds in DATASETS:
        sat, lvd = type_avg_drop(paired, "dinov3_sat", ds), type_avg_drop(paired, "dinov3_lvd", ds)
        add("F1 seeds 1-5", ds, sat[sat.index <= 5], lvd[lvd.index <= 5])
        xa, xb = _common(sat, lvd)
        d = (xa - xb).to_numpy()
        if len(d):
            signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * len(d))).reshape(len(d), -1).T
            null = np.abs((signs * d).mean(axis=1))
            p_exact = float((null >= abs(d.mean()) - 1e-12).mean())
        else:   # no common seed on this dataset yet: an n = 0 row (np.meshgrid of nothing cannot be reshaped)
            p_exact = float("nan")
        rows.append(dict(contrast="F1 sign-flip", dataset=ds, n=len(d), est=float(d.mean()) if len(d) else float("nan"), p=p_exact,
                         p_floor_n5=2.0 / 2 ** 5, seeds=",".join(str(int(x)) for x in xa.index)))
        d6 = add("N6 90% CI", ds, type_avg(sub, "dinov3_sat", ds, "drop", variant=v), type_avg(paired, "dinov3_lvd", ds, "drop"))
        to = tost_paired(d6, margin)
        rows[-1].update(ci_lo=to["ci_lo"], ci_hi=to["ci_hi"], p=to["p"], equivalent=bool(to["equivalent"]),
                        margin=margin)
        sd6 = float(np.std(d6, ddof=1)) if len(d6) > 1 else float("nan")
        rows.append(dict(contrast="N6 MDE", dataset=ds, n=len(d6), est=mde_paired(sd6, len(d6)), seeds=rows[-1]["seeds"]))
        # rule N5 as locked: the F1 minimum detectable effect at five seeds from the variance of seeds 1 to 3
        d3 = (sat[sat.index <= 3] - lvd[lvd.index <= 3]).dropna().to_numpy()
        rows.append(dict(contrast="N5 MDE at 3 seeds", dataset=ds, n=len(d3),
                         est=mde_paired(float(np.std(d3, ddof=1)), 5) if len(d3) > 1 else float("nan"), seeds="1,2,3"))
        d5 = (sat[sat.index <= 5] - lvd[lvd.index <= 5]).dropna().to_numpy()   # the look actually taken
        rows.append(dict(contrast="N5 MDE at 5 seeds", dataset=ds, n=len(d5),
                         est=mde_paired(float(np.std(d5, ddof=1)), 5) if len(d5) > 1 else float("nan"), seeds="1,2,3,4,5"))
        # F4 at L1 (the selected type of the dataset): clean quarter minus all noisy tiles, mean over the core models
        fa, fb = [], []
        for m in CORE_MODELS:
            fa.append(_rows(paired, model=m, dataset=ds, variant=sv, condition="clean").set_index("seed")["miou"] * 100.0
                      if sv is not None else pd.Series(dtype=float))
            fb.append(_rows(paired, model=m, dataset=ds, variant="", level="L1", condition=worst[ds]).set_index("seed")["miou"] * 100.0)
        add("F4 at L1", ds, _mean_across(fa), _mean_across(fb))
        add("Prithvi - TM", ds, type_avg_drop(paired, "prithvi_300m_tl", ds), type_avg_drop(paired, "terramind_l", ds))
        rn = type_avg_drop(paired, "resnet50", ds)
        add("DOFA - RN", ds, type_avg_drop(paired, "dofa_l", ds), rn)
        add("TM - RN", ds, type_avg_drop(paired, "terramind_l", ds), rn)
        w = worst[ds]
        for m in F3_MODELS:
            fz = _rows(paired, model=m, dataset=ds, variant=_frozen_variant(paired), level="L2", condition=w)
            ft = _rows(paired, model=m, dataset=ds, variant="", level="L2", condition=w)
            add(f"Frozen - FT {m}", ds, fz.set_index("seed")["miou"] * 100.0, ft.set_index("seed")["miou"] * 100.0)
        # memorization rate (%) at the selected type, DINOv3-SAT minus DINOv3-LVD, paired over all common seeds
        mem = [100.0 * pd.to_numeric(_rows(paired, model=m, dataset=ds, variant="", level="L2", condition=w)
                                     .set_index("seed")["mem_rate_at_best"], errors="coerce").dropna()
               for m in ("dinov3_sat", "dinov3_lvd")]
        add("Mem SAT - LVD", ds, *mem)
        # noisy-label L2 mIoU averaged over the four types, DINOv3-LVD minus DINOv3-SAT (points)
        add("Noisy LVD - SAT", ds, type_avg(paired, "dinov3_lvd", ds, "miou") * 100.0, type_avg(paired, "dinov3_sat", ds, "miou") * 100.0)
        # the same at a matched learning rate (SAT x1/3, block N6), and frozen SAT minus fine-tuned SAT x1/3
        sat13 = sub[sub.get("arm", pd.Series("", index=sub.index)).fillna("") == "N6 matched lr"] if "arm" in sub else sub.iloc[0:0]
        add("Noisy LVD - SAT N6", ds, type_avg(paired, "dinov3_lvd", ds, "miou") * 100.0,
            type_avg(sat13, "dinov3_sat", ds, "miou", variant=v) * 100.0)
        fz = _rows(paired, model="dinov3_sat", dataset=ds, variant=_frozen_variant(paired), level="L2", condition=w)
        ft13 = _rows(sat13, model="dinov3_sat", dataset=ds, variant=v, level="L2", condition=w)
        add("Frozen SAT - FT SAT N6", ds, fz.set_index("seed")["miou"] * 100.0, ft13.set_index("seed")["miou"] * 100.0)
    # F2 without the collapsed burn_scars runs (as in collapsed_sensitivity): 90 % interval and TOST at +-margin
    ds = "burn_scars"
    coll = paired[(paired["dataset"] == ds) & (paired["condition"] != "clean") & (paired["iou_c1"] < 0.15)
                  & paired["model"].isin(CORE_MODELS)]
    sel = paired.drop(coll.index)
    gfm = _mean_across([_type_avg_partial(sel, m, ds, paired) for m in GFMS_F2])
    d2 = add("F2 without collapsed 90% CI", ds, gfm, _type_avg_partial(sel, "resnet50", ds, paired))
    to = tost_paired(d2, margin)
    rows[-1].update(ci_lo=to["ci_lo"], ci_hi=to["ci_hi"], p=to["p"], equivalent=bool(to["equivalent"]), margin=margin)
    return pd.DataFrame(rows)


def within_model_tests(paired: pd.DataFrame) -> pd.DataFrame:
    """Paired t of the drop (clean - noisy, same seed) against 0, per noisy cell (exploratory)."""
    rows = []
    sub = paired[(paired["condition"] != "clean") & paired["drop"].notna()]
    for (m, ds, c, lv, v), g in sub.groupby(["model", "dataset", "condition", "level", "variant"], sort=True):
        res = paired_t(g["drop"].to_numpy())
        rows.append(dict(model=m, dataset=ds, condition=c, level=lv, variant=v, n=res["n"], drop=res["mean"],
                         sd=res["sd"], ci_lo=res["ci_lo"], ci_hi=res["ci_hi"], t=res["t"], p=res["p"],
                         retention=float(g["retention"].mean())))
    return pd.DataFrame(rows)


def between_model_tests(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, level: str = "L2",
                        types: tuple[str, ...] = NOISE_TYPES) -> pd.DataFrame:
    """Per dataset and L2 type, every model pair: per-seed drop difference (paired by realisation) and Welch."""
    rows = []
    for ds in sorted(paired["dataset"].unique()):
        for c in types:
            per = {m: _rows(paired, model=m, dataset=ds, condition=c, level=level, variant="").set_index("seed")["drop"]
                   for m in models}
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    if per[a].empty or per[b].empty:
                        continue
                    xa, xb = _common(per[a], per[b])
                    pt = paired_t((xa - xb).to_numpy())
                    wl = welch_t(per[a].to_numpy(), per[b].to_numpy())
                    rows.append(dict(dataset=ds, condition=c, model_a=a, model_b=b, n_paired=pt["n"],
                                     n_a=len(per[a]), n_b=len(per[b]), drop_a=float(per[a].mean()),
                                     drop_b=float(per[b].mean()), diff=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"],
                                     p_paired=pt["p"], welch_t=wl["t"], welch_df=wl["df"], welch_p=wl["p"]))
    return pd.DataFrame(rows)


def type_ranking(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, level: str = "L2") -> pd.DataFrame:
    """H1/H2: rank L2 types per dataset by mean drop over models (cell means, then mean over models).

    The paired difference between adjacent types and omission - boundary use (model, seed)
    units present for both types, t-CI over those units. Exploratory.
    """
    rows = []
    for ds in sorted(paired["dataset"].unique()):
        r = _rows(paired, dataset=ds, level=level, variant="", condition=list(NOISE_TYPES), model=list(models))
        cell = r.groupby(["condition", "model"])["drop"].mean().unstack("model")
        score = cell.mean(axis=1).reindex(list(NOISE_TYPES)).dropna().sort_values(ascending=False)
        wide = r.pivot_table(index=["model", "seed"], columns="condition", values="drop", aggfunc="first")
        order = list(score.index)
        for k, c in enumerate(order):
            row = dict(dataset=ds, rank=k + 1, condition=c, mean_drop=float(score[c]), n_models=int(cell.loc[c].notna().sum()),
                       n_runs=int(wide[c].notna().sum()) if c in wide else 0)
            if k + 1 < len(order):
                nxt = order[k + 1]
                d = (wide[c] - wide[nxt]).dropna().to_numpy()
                pt = paired_t(d)
                row.update(next_type=nxt, diff_to_next=pt["mean"], diff_ci_lo=pt["ci_lo"], diff_ci_hi=pt["ci_hi"],
                           diff_n=pt["n"])
            rows.append(row)
        if {"omission", "boundary"} <= set(wide.columns):
            d = (wide["omission"] - wide["boundary"]).dropna().to_numpy()
            pt = paired_t(d)
            rows.append(dict(dataset=ds, rank=np.nan, condition="H2: omission - boundary", mean_drop=pt["mean"],
                             diff_to_next=pt["mean"], diff_ci_lo=pt["ci_lo"], diff_ci_hi=pt["ci_hi"], diff_n=pt["n"]))
    return pd.DataFrame(rows)


def dataset_sensitivity(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """FLAIR-2 vs burn_scars: per model, mean L2 drop and retention over the 4 types (seed-paired across datasets)."""
    rows = []
    for m in models:
        rec = {"model": m}
        per = {}
        for ds in DATASETS:
            dr = type_avg(paired, m, ds, "drop")
            rt = type_avg(paired, m, ds, "retention")
            per[ds] = rt
            rec[f"drop_{ds}"], rec[f"ret_{ds}"], rec[f"n_{ds}"] = float(dr.mean()), float(rt.mean()), len(rt)
        a, b = _common(per["burn_scars"], per["flair2"])
        pt = paired_t((b - a).to_numpy() * 100.0)
        rec.update(ret_diff_flair_minus_burn_pts=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"], n=pt["n"])
        rows.append(rec)
    return pd.DataFrame(rows)


def seed_anomalies(paired: pd.DataFrame, robust_z: float = 3.5, min_dev_pts: float = 8.0) -> pd.DataFrame:
    """Runs whose mIoU is far from the rest of their cell (robust z on the median absolute deviation).

    A run is flagged when |x - median| > max(``min_dev_pts``, robust_z * 1.4826 * MAD) over the
    other seeds of the cell, so a single collapse in a 4-5 seed cell stands out. Also flags
    noisy runs that score above their clean baseline by more than 1 point.
    """
    rows = []
    for key, g in paired.groupby(["model", "dataset", "condition", "level", "variant"], sort=True):
        if len(g) < 3:
            continue
        x = g["miou"].to_numpy() * 100.0
        for i, r in enumerate(g.itertuples()):
            rest = np.delete(x, i)
            med = float(np.median(rest))
            mad = float(np.median(np.abs(rest - med))) * 1.4826
            thr = max(min_dev_pts, robust_z * mad)
            if abs(x[i] - med) > thr:
                rows.append(dict(zip(["model", "dataset", "condition", "level", "variant"], key), run_id=r.run_id,
                                 job_id=getattr(r, "job_id", ""), seed=int(r.seed), miou=x[i], cell_median_others=med,
                                 deviation=x[i] - med, threshold=thr, best_epoch=r.best_epoch, kind="outlier seed",
                                 minority_iou=float(np.nanmin([getattr(r, f"iou_c{k}", np.nan) for k in range(2)]))
                                 if r.dataset == "burn_scars" else float("nan")))
    neg = paired[(paired["condition"] != "clean") & (paired["drop"] < -1.0)]
    for r in neg.itertuples():
        rows.append(dict(model=r.model, dataset=r.dataset, condition=r.condition, level=r.level, variant=r.variant,
                         run_id=r.run_id, job_id=getattr(r, "job_id", ""), seed=int(r.seed), miou=r.miou * 100.0,
                         cell_median_others=float("nan"), deviation=-r.drop, threshold=1.0, best_epoch=r.best_epoch,
                         kind="noisy run above its clean baseline"))
    return pd.DataFrame(rows)


SEVERITY_COLS = ["dataset", "condition", "target", *[f"label_miou_r{k}" for k in range(1, 6)], "range_r1_5",
                 "outside_tol_r1_5", "seeds_used", "slope_drop_per_label_pt"]


def realisation_severity(paired: pd.DataFrame, calib_dir: Path, level: str = "L2") -> pd.DataFrame:
    """Label mIoU of each noise realisation (calibration JSON) against the models' drops.

    Calibration bisects the knob on realisation 1 only, so realisations 2-8 can miss the
    0.70 target. Per dataset and type: label mIoU per seed, and the slope of the per-run drop
    (centred per model) on the realisation's label mIoU (points of drop per point of label mIoU).
    """
    rows = []
    for ds in DATASETS:
        f = calib_dir / f"calibration_{ds}.json"
        if not f.exists():
            continue
        cal = json.loads(f.read_text())
        for e in cal.get("entries", []):
            if e.get("level") != level:
                continue
            lab = {int(r["noise_seed"]): 100.0 * float(r["miou"]) for r in e.get("realisations", [])}
            sub = _rows(paired, dataset=ds, condition=e["type"], level=level, variant="").copy()
            sub = sub[sub["seed"].isin(list(lab))]
            slope = float("nan")
            r15 = [lab[k] for k in range(1, 6) if k in lab]
            if len(sub) >= 4 and sub["seed"].nunique() >= 3 and np.ptp(r15) >= 2.0:
                sub["label_miou"] = sub["seed"].map(lab)
                y = sub["drop"] - sub.groupby("model")["drop"].transform("mean")
                x = sub["label_miou"] - sub.groupby("model")["label_miou"].transform("mean")
                if float((x ** 2).sum()) > 0:
                    slope = float((x * y).sum() / (x ** 2).sum())
            used = sorted(int(s) for s in sub["seed"].unique())
            rows.append(dict(dataset=ds, condition=e["type"], target=100.0 * float(e.get("target", np.nan)),
                             **{f"label_miou_r{k}": lab.get(k, np.nan) for k in range(1, 6)},
                             range_r1_5=float(np.ptp(r15)),
                             outside_tol_r1_5=",".join(f"r{k}" for k in range(1, 6)
                                                       if k in lab and abs(lab[k] - 100.0 * float(e.get("target", np.nan)))
                                                       > 100.0 * float(e.get("tolerance", cal.get("tolerance", 0.01)))),
                             seeds_used=",".join(map(str, used)), slope_drop_per_label_pt=slope))
    # the columns exist without a calibration file too (e.g. --calib pointing at nothing), so the callers that select
    # by dataset and type (omission_adjusted, type_ranking_seed_unit) get no rows instead of a KeyError
    return pd.DataFrame(rows, columns=SEVERITY_COLS)


# ------------------------------------------------------- further analyses


def flip_rates(calib_dir: Path, dataset: str, realisations: tuple[int, ...] = (1, 2, 3, 4, 5)) -> dict[tuple[str, str], float]:
    """Mean pixel flip rate (%) over realisations 1-5 per (type, level), from the calibration JSON."""
    f = calib_dir / f"calibration_{dataset}.json"
    if not f.exists():
        return {}
    out = {}
    for e in json.loads(f.read_text()).get("entries", []):
        v = [100.0 * float(r["pixel_change_rate"]) for r in e.get("realisations", [])
             if int(r["noise_seed"]) in realisations and r.get("pixel_change_rate") is not None]
        if v:
            out[(e["type"], e["level"])] = float(np.mean(v))
    return out


def flip_rate_ranking(cells: pd.DataFrame, calib_dir: Path, models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """Calibration sensitivity: rank the L2 types at a common flip rate per dataset.

    Per model x type, the cell-mean drop is interpolated linearly along the flip rate through
    (0, 0), (flip_L1, drop_L1) and (flip_L2, drop_L2), at the common rate = the smallest L2 flip rate
    of the four types. Types are ranked by the mean over models that have both L1 and L2 cells.
    """
    rows = []
    for ds in DATASETS:
        fr = flip_rates(calib_dir, ds)
        if not fr:
            continue
        common = min(fr[(t, "L2")] for t in NOISE_TYPES if (t, "L2") in fr)
        for t in NOISE_TYPES:
            vals = []
            for m in models:
                c1 = cells[(cells.model == m) & (cells.dataset == ds) & (cells.condition == t) & (cells.level == "L1")
                           & (cells.variant == "")]
                c2 = cells[(cells.model == m) & (cells.dataset == ds) & (cells.condition == t) & (cells.level == "L2")
                           & (cells.variant == "")]
                if c1.empty or c2.empty or (t, "L1") not in fr:
                    continue
                xs = [0.0, fr[(t, "L1")], fr[(t, "L2")]]
                ys = [0.0, float(c1.iloc[0].drop_mean), float(c2.iloc[0].drop_mean)]
                vals.append(float(np.interp(common, xs, ys)))
            l2 = cells[(cells.dataset == ds) & (cells.condition == t) & (cells.level == "L2") & (cells.variant == "")
                       & cells.model.isin(models)]["drop_mean"]
            rows.append(dict(dataset=ds, condition=t, common_flip_pct=common, flip_l1_pct=fr.get((t, "L1"), np.nan),
                             flip_l2_pct=fr.get((t, "L2"), np.nan), drop_at_common=float(np.mean(vals)) if vals else np.nan,
                             n_models=len(vals), drop_at_l2=float(l2.mean()) if len(l2) else np.nan))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["rank_common"] = out.groupby("dataset")["drop_at_common"].rank(ascending=False, method="first")
    out["rank_l2"] = out.groupby("dataset")["drop_at_l2"].rank(ascending=False, method="first")
    return out.sort_values(["dataset", "rank_common"]).reset_index(drop=True)


def break_even_table(cells: pd.DataFrame, worst: dict[str, str], models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """A4 break-even clean:noisy cost ratio per dataset from the model-mean mIoUs."""
    rows = []
    for ds in DATASETS:
        w = worst.get(ds)

        def mean_of(cond: str, level: str, variant: str) -> tuple[float, int]:
            r = cells[(cells.dataset == ds) & (cells.condition == cond) & (cells.level == level)
                      & (cells.variant == variant) & cells.model.isin(models)]
            return (float(r["miou_mean"].mean()) if len(r) else float("nan")), len(r)

        c25, n25 = mean_of("clean", "clean", "train_subset=clean25")
        c100, n100 = mean_of("clean", "clean", "")
        nz, nnz = mean_of(w, "L2", "") if w else (float("nan"), 0)
        be = break_even_ratio(c25 / 100, c100 / 100, nz / 100) if min(n25, n100, nnz) else \
            dict(f_star=float("nan"), ratio=float("nan"), extrapolated=True)
        rows.append(dict(dataset=ds, worst=w, miou_clean25=c25, miou_clean100=c100, miou_noisy100=nz,
                         n_models=min(n25, n100, nnz), f_star=be["f_star"], ratio=be["ratio"],
                         extrapolated=be["extrapolated"]))
    return pd.DataFrame(rows)


def winners_curse(paired: pd.DataFrame, worst: dict[str, str], drop_seed: int = 1) -> pd.DataFrame:
    """Every ablation contrast with all seeds and again without seed ``drop_seed`` (the C11 pick seed).

    F3 and F4 use the family arms. A5 and A6 are per-seed (ablation drop - main drop) at the worst L2
    type, averaged over their model. N6 is the matched-lr drop minus the SAT x1 drop, averaged over the
    4 L2 types. Paired t intervals.
    """
    rows = []
    for subset, sel in (("all seeds", paired), (f"without seed {drop_seed}", paired[paired["seed"] != drop_seed])):
        for ds in DATASETS:
            w = worst.get(ds)
            contrasts: dict[str, tuple[pd.Series, pd.Series]] = {}
            for fam, arm in (("F3", "A3"), ("F4", "A4")):
                try:
                    contrasts[arm] = family_arms(sel, fam, ds, worst)
                except (KeyError, ValueError, ZeroDivisionError):
                    pass
            for arm, m, v in (("A5", "dinov3_sat", "val_labels=clean"), ("A6", "resnet50", "init=random")):
                a = _rows(sel, model=m, dataset=ds, variant=v, level="L2", condition=w).set_index("seed")["drop"]
                b = _rows(sel, model=m, dataset=ds, variant="", level="L2", condition=w).set_index("seed")["drop"]
                contrasts[arm] = (a, b)
            mv = MATCHED_LR["variant"]
            n6 = sel[(sel.get("arm", pd.Series("", index=sel.index)) == "N6 matched lr") | (sel["variant"] != mv)]
            contrasts["N6"] = (type_avg(n6, "dinov3_sat", ds, "drop", variant=mv), type_avg(sel, "dinov3_sat", ds, "drop"))
            for arm, (a, b) in contrasts.items():
                xa, xb = _common(a, b)
                pt = paired_t((xa - xb).to_numpy())
                rows.append(dict(subset=subset, dataset=ds, arm=arm, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"],
                                 ci_hi=pt["ci_hi"], seeds=",".join(str(int(x)) for x in xa.index)))
    return pd.DataFrame(rows)


def memorisation_summary(paired: pd.DataFrame, worst: dict[str, str], models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """Memorisation rate (%) at the selected checkpoint at the worst L2 type, overall and per clean class.

    Mean over seeds with the 95 % t half-width (``mem_ci``, ``class_<k>_ci``). The main arm of every core model
    and, as ``dinov3_sat_n6``, the matched-lr arm of DINOv3-SAT (lr x1/3, block N6) (S4).
    """
    rows = []
    arms = [(m, "", m) for m in models] + [(MATCHED_LR["model"], MATCHED_LR["variant"], MATCHED_LR["model"] + "_n6")]
    for ds in DATASETS:
        w = worst.get(ds)
        for m, v, label in arms:
            r = _rows(paired, model=m, dataset=ds, variant=v, level="L2", condition=w)
            if v:
                arm = r.get("arm", pd.Series("", index=r.index)).fillna("")
                r = r[arm == "N6 matched lr"]
            if r.empty:
                continue
            pcs: dict[str, list[float]] = {}
            for js in r.get("mem_rate_per_class_at_best", pd.Series(dtype=object)).dropna():
                try:
                    for k, val in json.loads(js).items():
                        pcs.setdefault(k, []).append(100.0 * float(val))
                except (TypeError, ValueError):
                    continue
            mr = 100.0 * pd.to_numeric(r["mem_rate_at_best"], errors="coerce").dropna()
            mean, lo, hi = t_ci(mr.to_numpy())
            rec = dict(dataset=ds, model=label, condition=w, n=len(r), mem_rate=mean,
                       mem_ci=(hi - lo) / 2 if np.isfinite(hi) else np.nan)
            for k, vals in sorted(pcs.items(), key=lambda kv: int(kv[0])):
                cm, clo, chi = t_ci(np.asarray(vals))
                rec[f"class_{k}"] = cm
                rec[f"class_{k}_ci"] = (chi - clo) / 2 if np.isfinite(chi) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


ORIGINAL_DESIGN_BLOCKS = (*CORE_DESIGN_BLOCKS, *STRETCH_DESIGN_BLOCKS, *SEED_EXTENSION)


def original_design(paired: pd.DataFrame) -> pd.DataFrame:
    """Runs of the original design: its blocks (constants.CORE_DESIGN_BLOCKS and
    STRETCH_DESIGN_BLOCKS) and the seed-extension blocks that add seeds to its main-grid cells (SEED_EXTENSION: N5,
    N13). The later treatment blocks (decoders, matched rates, level LR, mitigation losses) and the extension
    datasets are left out. For the statistics that describe that design as a whole and are not keyed by an arm: the
    collapsed-run list and the hardware-mix screen (they had taken in every block that ran since)."""
    return paired[paired["block"].astype(str).isin(ORIGINAL_DESIGN_BLOCKS)]


def collapsed_runs(paired: pd.DataFrame, threshold: float = 0.15, models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """Analysed noisy burn_scars runs of ``models`` in ``paired`` whose burn-class (class 1) test IoU is below
    ``threshold``, with their block. stats.run passes ``original_design(paired)`` for the collapsed-run table
    and the rest of the table for stats_collapsed_treatment.csv."""
    r = paired[(paired.dataset == "burn_scars") & (paired.condition != "clean") & (paired["iou_c1"] < threshold)
               & paired.model.isin(models)]
    cols = ["run_id", "job_id", "model", "condition", "level", "variant", "seed", "iou_c1", "best_epoch"]
    return r[cols + (["block"] if "block" in r.columns else [])].reset_index(drop=True)


def gpu_hours(manifest: Path, core_blocks: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "N1", "N2",
                                                                "N3", "N4", "N5", "N6")) -> dict[str, float]:
    """Sum of per-run wall time (hours) over finished run dirs in MANIFEST.csv: all blocks and core blocks."""
    if not manifest.exists():
        return {}
    m = pd.read_csv(manifest, low_memory=False)
    m = m[m["done"].astype(str).str.lower() == "true"]
    wall = pd.to_numeric(m["wall_min"], errors="coerce").fillna(0.0)
    core = m["block"].isin(core_blocks)
    return {"gpu_hours_all": float(wall.sum() / 60.0), "gpu_hours_core": float(wall[core].sum() / 60.0),
            "n_runs_all": int(len(m)), "n_runs_core": int(core.sum())}


def lr_sensitivity(paired: pd.DataFrame, blocks: tuple[str, ...] = ("A1", "A2", "N1", "S1")) -> pd.DataFrame:
    """Clean seed-1 lr probes (N1 for SAT, A2 for LVD) next to the main-arm run (A1; S1 on Sen1Floods11, the
    main-rate reference there): test and clean-val mIoU per lr multiplier, from the probe ``blocks`` only. A D
    block's clean seed-1 runs at x1 / x1/3 (its main arm and its mlr arm) and the N8 / N12 rate arms are never lr probes
    (they would have entered by variant alone)."""
    r = paired[(paired["condition"] == "clean") & (paired["seed"] == 1) & paired["block"].astype(str).isin(list(blocks))
               & paired["model"].isin(["dinov3_sat", "dinov3_lvd"])]
    r = r[r["variant"].isin(["", "lr_mult=0.3333", "lr_mult=3", "lr_mult=1"])]
    return r[["model", "dataset", "variant", "block", "job_id", "miou", "val_miou_clean_at_best"]].assign(
        miou=lambda d: d["miou"] * 100, val_miou_clean_at_best=lambda d: d["val_miou_clean_at_best"] * 100
    ).sort_values(["model", "dataset", "variant"]).reset_index(drop=True)


# ------------------------------------------------ secondary analyses

BOUNDARY_BANDS = (("narrow", "boundary_miou_d"), ("wide", "boundary_miou_2pct"))  # 3 px band, 2 % of the tile diagonal
GPU_CLASS = {"NVIDIA RTX PRO 6000 Blackwell Workstation Edition": "RTX PRO 6000", "NVIDIA GeForce RTX 4090": "RTX 4090",
             "NVIDIA GB10": "GB10"}


def boundary_drop_by_type(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, level: str = "L2") -> pd.DataFrame:
    """Paired boundary-mIoU drop (points) per dataset, band, model and L2 type, plus the ranking over types.

    ``narrow`` is the configured 3 px band (``bdrop`` in paired.csv), ``wide`` the band of 2 % of the tile diagonal
    (14 px at 512 px). Both drops are clean minus noisy boundary mIoU of the same model and seed, the clean value
    taken from the run that ``clean_run_id`` names. Rows with model ``mean`` average over models and carry the
    rank, the paired gap to the next type and its t interval over (model, seed) units, like type_ranking.
    """
    rows = []
    for band, col in BOUNDARY_BANDS:
        look = paired.set_index("run_id")[col].to_dict()
        sub = paired[(paired["variant"] == "") & paired["model"].isin(models) & (paired["level"] == level)
                     & paired["condition"].isin(NOISE_TYPES)].copy()
        sub["b_clean"] = sub["clean_run_id"].map(look)
        sub["bd"] = (sub["b_clean"].astype(float) - sub[col].astype(float)) * 100.0
        sub = sub.dropna(subset=["bd"])
        for ds in DATASETS:
            s = sub[sub["dataset"] == ds]
            if s.empty:
                continue
            for m in models:
                for t in NOISE_TYPES:
                    x = s[(s["model"] == m) & (s["condition"] == t)]["bd"].to_numpy()
                    if len(x) == 0:
                        continue
                    mean, lo, hi = t_ci(x)
                    rows.append(dict(dataset=ds, band=band, model=m, condition=t, n=len(x), mean=mean, ci_lo=lo, ci_hi=hi))
            cell = s.groupby(["condition", "model"])["bd"].mean().unstack("model")
            score = cell.mean(axis=1).reindex(list(NOISE_TYPES)).dropna().sort_values(ascending=False)
            wide = s.pivot_table(index=["model", "seed"], columns="condition", values="bd", aggfunc="first")
            order = list(score.index)
            for k, t in enumerate(order):
                row = dict(dataset=ds, band=band, model="mean", condition=t, n=int(wide[t].notna().sum()),
                           mean=float(score[t]), ci_lo=np.nan, ci_hi=np.nan, rank=k + 1)
                if k + 1 < len(order):
                    nxt = order[k + 1]
                    pt = paired_t((wide[t] - wide[nxt]).dropna().to_numpy())
                    row.update(next_type=nxt, diff_to_next=pt["mean"], diff_ci_lo=pt["ci_lo"], diff_ci_hi=pt["ci_hi"],
                               diff_n=pt["n"])
                rows.append(row)
            # the paired shift - omission and shift - boundary gaps whatever the adjacency in the ranking
            for t in ("omission", "boundary"):
                if "shift" in wide and t in wide:
                    pt = paired_t((wide["shift"] - wide[t]).dropna().to_numpy())
                    rows.append(dict(dataset=ds, band=band, model="pair", condition=f"shift-{t}", n=pt["n"],
                                     mean=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"]))
    return pd.DataFrame(rows)


def perclass_drop_flair(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, level: str = "L2",
                        n_classes: int = 13) -> pd.DataFrame:
    """Per-class paired IoU drop (points) on FLAIR-2 at L2 for every type.

    Clean class IoU minus noisy class IoU of the same model and seed. Rows with model ``all`` pool the (model, seed)
    units of the five core models with a t interval, the other rows are per model.
    """
    rows = []
    p = paired[(paired["dataset"] == "flair2") & (paired["variant"] == "") & paired["model"].isin(models)]
    clean = p[p["condition"] == "clean"].set_index(["model", "seed"])
    noisy = p[(p["level"] == level) & p["condition"].isin(NOISE_TYPES)]
    for k in range(n_classes):
        col = f"iou_c{k}"
        if col not in p.columns:
            continue
        cl = pd.to_numeric(clean[col], errors="coerce")
        for t in NOISE_TYPES:
            s = pd.to_numeric(noisy[noisy["condition"] == t].set_index(["model", "seed"])[col], errors="coerce")
            idx = s.index.intersection(cl.index)
            d = ((cl.loc[idx] - s.loc[idx]) * 100.0).dropna()
            if d.empty:
                continue
            pt = paired_t(d.to_numpy())
            rows.append(dict(class_id=k, condition=t, model="all", n=pt["n"], drop=pt["mean"], ci_lo=pt["ci_lo"],
                             ci_hi=pt["ci_hi"], clean_iou=float(100 * cl.loc[idx].mean())))
            for m in models:
                if m not in d.index.get_level_values("model"):
                    continue
                dm = d.xs(m, level="model").to_numpy()
                mean, lo, hi = t_ci(dm)
                rows.append(dict(class_id=k, condition=t, model=m, n=len(dm), drop=mean, ci_lo=lo, ci_hi=hi,
                                 clean_iou=float(100 * cl.xs(m, level="model").loc[d.xs(m, level="model").index].mean())))
    return pd.DataFrame(rows)


def _realisation_label_miou(calib_dir: Path, dataset: str, condition: str, level: str) -> dict[int, float]:
    """Label mIoU (points) of every realization of one (type, level) from the calibration JSON, keyed by seed."""
    f = calib_dir / f"calibration_{dataset}.json"
    if not f.exists():
        return {}
    for e in json.loads(f.read_text()).get("entries", []):
        if e.get("type") == condition and e.get("level") == level:
            return {int(r["noise_seed"]): 100.0 * float(r["miou"]) for r in e.get("realisations", [])}
    return {}


def _centred_slope(runs: pd.DataFrame, lab: dict[int, float]) -> float:
    """Slope of the per-model-centred drop on the realization label mIoU (points per point), NaN if undetermined."""
    sub = runs[runs["seed"].isin(list(lab))].copy()
    if len(sub) < 4 or sub["seed"].nunique() < 3:
        return float("nan")
    sub["label_miou"] = sub["seed"].map(lab)
    y = sub["drop"] - sub.groupby("model")["drop"].transform("mean")
    x = sub["label_miou"] - sub.groupby("model")["label_miou"].transform("mean")
    return float((x * y).sum() / (x ** 2).sum()) if float((x ** 2).sum()) > 0 else float("nan")


def omission_adjusted(paired: pd.DataFrame, calib_dir: Path, worst: dict[str, str] | None = None, level: str = "L2",
                      models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """Omission drops rescaled to the calibration target with the realization-severity slope.

    Per run, adjusted = drop + slope * (target - label mIoU of its realization), with the per-dataset slope of
    realisation_severity (points of drop per label-mIoU point, centred per model). Every realization in the
    calibration JSON is used, so the (model, seed) base equals that of the type ranking (31 units with N5).
    Rows: per model and the mean over models (raw and adjusted omission drop), the H2 contrast omission - boundary
    raw and adjusted over (model, seed) units with t intervals, the rank of the raw and the adjusted omission mean
    among the four L2 type means (the other three types raw), and, on a dataset whose selected type is omission,
    the F3 and F4 family contrasts raw and adjusted over seeds. For F3 the frozen arm is rescaled with its own
    slope from the A3 omission runs (the main slope if that cannot be estimated) and the fine-tuned arm with the
    main slope. For F4 the noisy arm's mIoU moves by -slope * (target - label mIoU) and the clean-subset arm is
    unchanged. Holm p of the adjusted test pairs it with the raw test of the other dataset, as in the family.
    """
    rows = []
    sev = realisation_severity(paired, calib_dir, level)
    for ds in DATASETS:
        e = sev[(sev["dataset"] == ds) & (sev["condition"] == "omission")]
        if e.empty:
            continue
        e = e.iloc[0]
        slope, target = float(e["slope_drop_per_label_pt"]), float(e["target"])
        if not np.isfinite(slope):
            continue
        lab = _realisation_label_miou(calib_dir, ds, "omission", level) or \
            {k: float(e[f"label_miou_r{k}"]) for k in range(1, 6) if np.isfinite(e[f"label_miou_r{k}"])}
        om = _rows(paired, dataset=ds, condition="omission", level=level, variant="", model=list(models)).copy()
        om = om[om["seed"].isin(list(lab))]
        om["label_miou"] = om["seed"].map(lab)
        om["adj"] = om["drop"] + slope * (target - om["label_miou"])
        for m in list(models) + ["mean"]:
            s = om if m == "mean" else om[om["model"] == m]
            rows.append(dict(dataset=ds, model=m, kind="omission drop", n=len(s), raw=float(s["drop"].mean()),
                             adjusted=float(s["adj"].mean()), slope=slope, target=target))
        bd = _rows(paired, dataset=ds, condition="boundary", level=level, variant="", model=list(models)) \
            .set_index(["model", "seed"])["drop"]
        oi = om.set_index(["model", "seed"])
        idx = oi.index.intersection(bd.index)
        for kind, col in (("H2 raw", "drop"), ("H2 adjusted", "adj")):
            pt = paired_t((oi.loc[idx, col] - bd.loc[idx]).to_numpy())
            rows.append(dict(dataset=ds, model="all", kind=kind, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"],
                             ci_hi=pt["ci_hi"], slope=slope, target=target))
        means = {}
        for t in NOISE_TYPES:
            r = _rows(paired, dataset=ds, condition=t, level=level, variant="", model=list(models))
            means[t] = float(r.groupby("model")["drop"].mean().mean()) if len(r) else np.nan
        for kind, val in (("omission rank raw", means["omission"]), ("omission rank adjusted", float(om["adj"].mean()))):
            others = [v for t, v in means.items() if t != "omission" and np.isfinite(v)]
            rows.append(dict(dataset=ds, model="all", kind=kind, n=len(om), est=val,
                             rank=1 + sum(v > val for v in others), slope=slope, target=target))
        if not worst or worst.get(ds) != "omission":
            continue
        other = [d for d in DATASETS if d != ds]
        # F3: frozen - fine-tuned drop at omission L2 over F3_MODELS, both arms rescaled per (model, seed)
        fz_runs = _rows(paired, dataset=ds, condition="omission", level=level, variant=_frozen_variant(paired),
                        model=list(F3_MODELS))
        slope_fz = _centred_slope(fz_runs, lab)
        if not np.isfinite(slope_fz):
            slope_fz = slope
        fz_adj, fl_adj, fz_raw, fl_raw = [], [], [], []
        for m in F3_MODELS:
            a = fz_runs[fz_runs["model"] == m].set_index("seed")["drop"]
            b = om[om["model"] == m].set_index("seed")["drop"]
            a, b = a[a.index.isin(list(lab))], b[b.index.isin(list(lab))]
            fz_raw.append(a)
            fl_raw.append(b)
            fz_adj.append(a + slope_fz * (target - a.index.map(lab).to_numpy()))
            fl_adj.append(b + slope * (target - b.index.map(lab).to_numpy()))
        _family_adjusted_rows(rows, paired, worst, "F3", ds, other, fz_raw, fl_raw, fz_adj, fl_adj,
                              slope=slope, slope_arm=slope_fz, target=target)
        # F4: mIoU of the 25 % clean arm - mIoU of the noisy arm, the noisy arm rescaled per (model, seed)
        sv = _subset_variant(paired)
        a_raw, b_raw, b_adj = [], [], []
        for m in models:
            ra = _rows(paired, model=m, dataset=ds, variant=sv, condition="clean").set_index("seed")["miou"] * 100.0
            rb = om[om["model"] == m].set_index("seed")
            rb = rb[rb.index.isin(list(lab))]
            a_raw.append(ra)
            b_raw.append(rb["miou"] * 100.0)
            b_adj.append(rb["miou"] * 100.0 - slope * (target - rb.index.map(lab).to_numpy()))
        _family_adjusted_rows(rows, paired, worst, "F4", ds, other, a_raw, b_raw, a_raw, b_adj,
                              slope=slope, slope_arm=float("nan"), target=target)
    return pd.DataFrame(rows)


STRETCH = {"prithvi_300m_tl": "", "resnet50_ssl4eo": "", "vitl_random": "init=random", "dinov3_convnext_l": ""}  # model -> main variant


def stretch_contrasts(paired: pd.DataFrame, worst: dict[str, str]) -> pd.DataFrame:
    """Extension blocks S1 to S6: paired per-seed contrasts with t intervals, no Holm family.

    Rows carry ``stem`` (the row key), ``dataset``, ``n``, ``est``, ``ci_lo``, ``ci_hi``, ``mean_a``, ``mean_b``.
    S3 to S6: the L2 drop averaged over the four types of the extension model minus that of its reference
    (Prithvi - DOFA-L, SSL4EO R50 - ImageNet R50, random ViT-L - SAT and - LVD, ConvNeXt-L - SAT and - LVD), and
    the F4-style budget contrast mIoU(25 % clean) - mIoU(all tiles, selected L2 type) of the extension model.
    S1: the hand-minus-Otsu drop on Sen1Floods11 per core model and over (model, seed) units. S2: the omission
    L2 drop with the class-weighted loss minus the main-grid drop of the same model and seed on FLAIR-2.
    """
    rows: list[dict[str, Any]] = []

    def add(stem: str, ds: str, a: pd.Series, b: pd.Series) -> None:
        xa, xb = _common(a, b)
        if len(xa) == 0:
            return
        pt = paired_t((xa - xb).to_numpy())
        rows.append(dict(stem=stem, dataset=ds, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"],
                         mean_a=float(xa.mean()), mean_b=float(xb.mean()),
                         seeds=",".join(str(int(s)) for s in xa.index) if xa.index.nlevels == 1 else ""))

    pairs = {"S3-drop-DOFA": ("prithvi_300m_tl", "dofa_l"), "S4-drop-RN": ("resnet50_ssl4eo", "resnet50"),
             "S5-drop-SAT": ("vitl_random", "dinov3_sat"), "S5-drop-LVD": ("vitl_random", "dinov3_lvd"),
             "S6-drop-SAT": ("dinov3_convnext_l", "dinov3_sat"), "S6-drop-LVD": ("dinov3_convnext_l", "dinov3_lvd")}
    budget = {"S3-budget": "prithvi_300m_tl", "S4-budget": "resnet50_ssl4eo", "S5-budget": "vitl_random",
              "S6-budget": "dinov3_convnext_l"}
    for ds in DATASETS:
        for stem, (a, b) in pairs.items():
            add(stem, ds, type_avg_drop(paired, a, ds, variant=STRETCH.get(a, "")),
                type_avg_drop(paired, b, ds, variant=STRETCH.get(b, "")))
            add(stem.replace("-drop-", "-ret-"), ds, type_avg(paired, a, ds, "retention", variant=STRETCH.get(a, "")) * 100.0,
                type_avg(paired, b, ds, "retention", variant=STRETCH.get(b, "")) * 100.0)
        w = worst.get(ds)
        for stem, m in budget.items():
            base = STRETCH[m]
            sv = ";".join(x for x in (base, "train_subset=clean25") if x)
            ra = _rows(paired, model=m, dataset=ds, variant=sv, condition="clean").set_index("seed")["miou"] * 100.0
            rb = _rows(paired, model=m, dataset=ds, variant=base, level="L2", condition=w).set_index("seed")["miou"] * 100.0
            add(stem, ds, ra, rb)
        # S2: class-weighted loss under omission L2 (own clean arm) against the main-grid omission drop
        for m in CORE_MODELS:
            a = _rows(paired, model=m, dataset=ds, variant="class_weighted=true", level="L2", condition="omission").set_index("seed")["drop"]
            b = _rows(paired, model=m, dataset=ds, variant="", level="L2", condition="omission").set_index("seed")["drop"]
            if len(a):
                add(f"S2-delta-{MODEL_SHORT_STEM.get(m, m)}", ds, a, b)
    # S1: hand against Otsu labels on Sen1Floods11, per model (drop = clean - otsu of the same seed) and pooled
    s1 = _rows(paired, dataset="sen1floods11", condition="otsu", level="L2", variant="")
    if len(s1):
        for m in CORE_MODELS:
            r = s1[s1["model"] == m].set_index("seed")["drop"]
            if len(r):
                add(f"S1-drop-{MODEL_SHORT_STEM.get(m, m)}", "sen1floods11", r, r * 0.0)
        pooled = s1[s1["model"].isin(CORE_MODELS)].set_index(["model", "seed"])["drop"]
        add("S1-drop-mean", "sen1floods11", pooled, pooled * 0.0)
    return pd.DataFrame(rows)

def type_ranking_seed_unit(paired: pd.DataFrame, calib_dir: Path | None = None, models: tuple[str, ...] = CORE_MODELS,
                           level: str = "L2", datasets: tuple[str, ...] = DATASETS) -> pd.DataFrame:
    """H1 and H2 with the seed as the unit: the drop of each type is averaged over the core models
    within each seed that every model and type holds, and the contrast is paired across those seeds (n = 5).

    Rows per dataset: H1 (the type nearest shift by (model, seed) ranking minus shift), H2 (omission minus boundary)
    and, when ``calib_dir`` is given, H2 with the omission drops rescaled to the calibration target as in
    omission_adjusted. Columns: dataset, contrast, type_a, type_b, n, est, ci_lo, ci_hi, seeds. Only the ``datasets``
    of the core design (the D blocks' type ranking is stats.extension_contrasts'); a dataset whose L2 drops are all NaN
    (every clean run still queued) or miss a type gets no rows.
    """
    rows: list[dict[str, Any]] = []
    sev = realisation_severity(paired, calib_dir, level) if calib_dir is not None else None
    for ds in sorted(set(paired["dataset"].unique()) & set(datasets)):
        r = _rows(paired, dataset=ds, level=level, variant="", condition=list(NOISE_TYPES), model=list(models))
        if r.empty:
            continue
        cell = r.groupby(["condition", "model"])["drop"].mean().unstack("model")
        score = cell.mean(axis=1).reindex(list(NOISE_TYPES)).dropna().sort_values(ascending=False)
        order = list(score.index)
        if len(order) < 4 or order[-1] != "shift":
            continue
        wide = r.pivot_table(index=["seed", "model"], columns="condition", values="drop", aggfunc="first")
        full = wide.dropna().reset_index()
        counts = full.groupby("seed")["model"].nunique()
        seeds = sorted(int(x) for x in counts[counts == len(models)].index)
        full = full[full["seed"].isin(seeds)]
        per_seed = full.groupby("seed")[list(NOISE_TYPES)].mean()
        contrasts = [("H1", order[2], "shift", per_seed[order[2]] - per_seed["shift"]),
                     ("H2", "omission", "boundary", per_seed["omission"] - per_seed["boundary"])]
        if sev is not None:
            e = sev[(sev["dataset"] == ds) & (sev["condition"] == "omission")]
            if not e.empty and np.isfinite(float(e.iloc[0]["slope_drop_per_label_pt"])):
                e = e.iloc[0]
                slope, target = float(e["slope_drop_per_label_pt"]), float(e["target"])
                lab = _realisation_label_miou(calib_dir, ds, "omission", level) or \
                    {k: float(e[f"label_miou_r{k}"]) for k in range(1, 6) if np.isfinite(e[f"label_miou_r{k}"])}
                adj = full.copy()
                adj = adj[adj["seed"].isin(list(lab))]
                adj["omission"] = adj["omission"] + slope * (target - adj["seed"].map(lab))
                ps = adj.groupby("seed")[["omission", "boundary"]].mean()
                contrasts.append(("H2 adjusted", "omission", "boundary", ps["omission"] - ps["boundary"]))
        for name, a, b, d in contrasts:
            d = d.dropna()
            if len(d) < 2:
                continue
            pt = paired_t(d.to_numpy())
            rows.append(dict(dataset=ds, contrast=name, type_a=a, type_b=b, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"],
                             ci_hi=pt["ci_hi"], seeds=",".join(str(int(x)) for x in d.index)))
    return pd.DataFrame(rows)


def hardware_cells_by_class(paired: pd.DataFrame, model: str = "prithvi_300m_tl") -> pd.DataFrame:
    """Cells of one model whose analysed runs span two or more GPU classes, with the per-class mean and its range.

    Per cell (dataset, condition, level, variant): the number of runs and classes, the mean paired drop per class
    (clean cells: the mean test mIoU in points), the range max minus min over the classes and the seeds per class.
    The seeds differ between classes, so the range mixes the seed effect with the hardware term.
    """
    rows = []
    p = paired[paired["model"] == model]
    for key, g in p.groupby(["dataset", "condition", "level", "variant"], sort=True):
        per = g.groupby("gpu_name")
        if len(per.groups) < 2:
            continue
        val = "miou" if key[1] == "clean" else "drop"
        means = per[val].mean() * (100.0 if val == "miou" else 1.0)
        rows.append(dict(model=model, dataset=key[0], condition=key[1], level=key[2], variant=key[3], n=len(g),
                         n_classes=len(means), quantity=val, range=float(means.max() - means.min()),
                         classes=" / ".join(f"{gpu_short(k)} {v:.1f} (seeds {','.join(str(int(s)) for s in sorted(per.get_group(k)['seed']))})"
                                            for k, v in means.sort_index().items())))
    return pd.DataFrame(rows)


EXT_MODELS = ("prithvi_300m_tl", "resnet50_ssl4eo", "vitl_random", "dinov3_convnext_l")   # S3 to S6


def otsu_label_quality(data_root: Path | None = None, split_dir: str = "v1.1/splits/flood_handlabeled",
                       label_dir: str = "v1.1/data/flood_events/HandLabeled") -> pd.DataFrame:
    """Label mIoU and flip rate of the Sen1Floods11 Otsu labels against the hand labels (existing masks only).

    Scores the S1OtsuLabelHand masks of the training and validation tiles (the labels the S1 Otsu arm trains and
    validates on) against the LabelHand masks with the agreement metrics of the calibration (geocv.noise.metrics):
    class-averaged IoU over the two classes and the fraction of labeled pixels whose label changed. Pixels without a
    label in either product are excluded. Rows: train, valid and both; empty when the data or rasterio is absent.
    """
    import os

    root = Path(data_root or os.environ.get("GEOCV_DATA", os.path.expanduser("~/data/geocv"))) / "sen1floods11"
    try:
        import rasterio
        from geocv.noise.metrics import AgreementStats
    except Exception:  # noqa: BLE001 - optional dependency on the training environment
        return pd.DataFrame()
    if not (root / split_dir).is_dir():
        return pd.DataFrame()
    stats: dict[str, Any] = {}
    for split in ("train", "valid"):
        f = root / split_dir / f"flood_{split}_data.txt"
        if not f.is_file():
            return pd.DataFrame()
        st = AgreementStats(n_classes=2, ignore_index=-1)
        for loc in [ln.strip() for ln in f.read_text().splitlines() if ln.strip()]:
            with rasterio.open(root / label_dir / "LabelHand" / f"{loc}_LabelHand.tif") as src:
                hand = src.read(1).astype(np.int64)
            with rasterio.open(root / label_dir / "S1OtsuLabelHand" / f"{loc}_S1OtsuLabelHand.tif") as src:
                otsu = src.read(1).astype(np.int64)
            hand = np.where(otsu < 0, -1, hand)   # unlabeled in either product is excluded
            otsu = np.where(hand < 0, 0, otsu)
            st.add(hand, otsu)
        stats[split] = st
    both = AgreementStats(n_classes=2, ignore_index=-1)
    for st in stats.values():
        both.merge(st)
    stats["both"] = both
    rows = []
    for split, st in stats.items():
        pc = st.per_class_iou
        rows.append(dict(split=split, n_tiles=st.n_tiles, label_miou=100.0 * st.miou, flip_rate=100.0 * st.pixel_change_rate,
                         iou_not_water=100.0 * pc.get(0, float("nan")), iou_water=100.0 * pc.get(1, float("nan")),
                         valid_px=st.valid))
    return pd.DataFrame(rows)


MODEL_SHORT_STEM = {"dinov3_sat": "SAT", "dinov3_lvd": "LVD", "dofa_l": "DOFA", "terramind_l": "TM", "resnet50": "RN"}


def _family_adjusted_rows(rows: list[dict[str, Any]], paired: pd.DataFrame, worst: dict[str, str], fam: str, ds: str,
                          other: list[str], a_raw: list[pd.Series], b_raw: list[pd.Series],
                          a_adj: list[pd.Series], b_adj: list[pd.Series], slope: float, slope_arm: float,
                          target: float) -> None:
    """Append the raw and the realization-adjusted rows of one family on one dataset (paired t over seeds)."""
    p_other = float("nan")
    for od in other:
        try:
            oa, ob = family_arms(paired, fam, od, worst)
            p_other = paired_t((oa - ob).to_numpy())["p"]
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    for kind, a, b in ((f"{fam} raw", a_raw, b_raw), (f"{fam} adjusted", a_adj, b_adj)):
        xa, xb = _common(_mean_across(a), _mean_across(b))
        pt = paired_t((xa - xb).to_numpy())
        ph = holm([p_other, pt["p"]], m=2)[1]
        rows.append(dict(dataset=ds, model="all", kind=kind, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"],
                         ci_hi=pt["ci_hi"], p_raw=pt["p"], p_holm=ph, slope=slope, slope_arm=slope_arm, target=target,
                         seeds=",".join(str(int(x)) for x in xa.index)))


def _type_avg_partial(paired: pd.DataFrame, model: str, dataset: str, complete: pd.DataFrame, level: str = "L2") -> pd.Series:
    """Per-seed drop over the L2 types, on the seeds that hold all four types in ``complete`` (the unfiltered table).

    Types removed from ``paired`` (collapsed runs) leave the seed in place and the mean runs over the types left.
    """
    seeds = type_avg_drop(complete, model, dataset, level=level).index
    r = _rows(paired, model=model, dataset=dataset, variant="", level=level, condition=list(NOISE_TYPES))
    wide = r.pivot_table(index="seed", columns="condition", values="drop", aggfunc="first")
    return wide.reindex(seeds).mean(axis=1, skipna=True).dropna()


def collapsed_sensitivity(paired: pd.DataFrame, worst: dict[str, str], threshold: float = 0.15,
                          dataset: str = "burn_scars") -> pd.DataFrame:
    """F1 to F4, H2 and the L2 type means on burn_scars with and without the collapsed runs.

    Collapsed runs are those of collapsed_runs. F1 and F2 keep the seeds of the primary test and average the
    types left in each seed (a seed loses a type, not the seed), F3 and F4 use family_arms on the filtered table
    (a seed with a collapsed arm run is lost), H2 and the type means lose the collapsed (model, seed) units. The
    inclusive result stays primary.
    """
    coll = paired[(paired["dataset"] == dataset) & (paired["condition"] != "clean") & (paired["iou_c1"] < threshold)
                  & paired["model"].isin(CORE_MODELS)]
    rows = []
    for subset, sel in (("all runs", paired), ("without collapsed", paired.drop(coll.index))):
        f1 = _common(_type_avg_partial(sel, "dinov3_sat", dataset, paired), _type_avg_partial(sel, "dinov3_lvd", dataset, paired))
        gfm = _mean_across([_type_avg_partial(sel, m, dataset, paired) for m in GFMS_F2])
        f2 = _common(gfm, _type_avg_partial(sel, "resnet50", dataset, paired))
        contrasts = {"F1": f1, "F2": f2}
        for fam in ("F3", "F4"):
            try:
                contrasts[fam] = family_arms(sel, fam, dataset, worst)
            except (KeyError, ValueError, ZeroDivisionError):
                pass
        for name, (a, b) in contrasts.items():
            pt = paired_t((a - b).to_numpy())
            rows.append(dict(subset=subset, contrast=name, n=pt["n"], est=pt["mean"], ci_lo=pt["ci_lo"], ci_hi=pt["ci_hi"],
                             seeds=",".join(str(int(s)) for s in a.index)))
        rk = type_ranking(sel)
        rk = rk[rk["dataset"] == dataset]
        h2 = rk[rk["condition"].astype(str).str.startswith("H2")]
        if len(h2):
            h2 = h2.iloc[0]
            rows.append(dict(subset=subset, contrast="H2", n=int(h2["diff_n"]), est=float(h2["diff_to_next"]),
                             ci_lo=float(h2["diff_ci_lo"]), ci_hi=float(h2["diff_ci_hi"]), seeds=""))
        for r in rk[rk["rank"].notna()].itertuples():
            rows.append(dict(subset=subset, contrast=f"mean drop {r.condition}", n=int(r.n_runs), est=float(r.mean_drop),
                             ci_lo=np.nan, ci_hi=np.nan, seeds="", rank=int(r.rank)))
    return pd.DataFrame(rows)


def break_even_detail(cells: pd.DataFrame, paired: pd.DataFrame, worst: dict[str, str],
                      models: tuple[str, ...] = CORE_MODELS, frac: float = 0.25) -> pd.DataFrame:
    """A4 break-even ratio per model (cell means) and per seed (model means within the seed).

    Same two-point log-linear interpolation as break_even_table; ``unit`` is ``model`` or ``seed``.
    """
    rows = []
    try:
        sv = _subset_variant(paired)
    except ValueError:
        return pd.DataFrame(rows)
    for ds in DATASETS:
        w = worst.get(ds)
        if not w:
            continue
        for m in models:
            def one(cond: str, level: str, variant: str) -> float:
                r = cells[(cells.model == m) & (cells.dataset == ds) & (cells.condition == cond) & (cells.level == level)
                          & (cells.variant == variant)]
                return float(r.iloc[0].miou_mean) if len(r) else float("nan")
            c25, c100, nz = one("clean", "clean", sv), one("clean", "clean", ""), one(w, "L2", "")
            if not all(np.isfinite([c25, c100, nz])):
                continue
            be = break_even_ratio(c25 / 100, c100 / 100, nz / 100, frac)
            rows.append(dict(dataset=ds, unit="model", key=m, miou_clean25=c25, miou_clean100=c100, miou_noisy100=nz, **be))
        a = _rows(paired, dataset=ds, variant=sv, condition="clean", model=list(models))
        b = _rows(paired, dataset=ds, variant="", condition="clean", model=list(models))
        c = _rows(paired, dataset=ds, variant="", level="L2", condition=w, model=list(models))
        seeds = sorted(set(a["seed"]) & set(b["seed"]) & set(c["seed"]))
        for s in seeds:
            sa, sb, sc = (x[x["seed"] == s] for x in (a, b, c))
            if not (len(sa) == len(sb) == len(sc) == len(models)):
                continue
            c25, c100, nz = (float(100 * x["miou"].mean()) for x in (sa, sb, sc))
            be = break_even_ratio(c25 / 100, c100 / 100, nz / 100, frac)
            rows.append(dict(dataset=ds, unit="seed", key=str(int(s)), miou_clean25=c25, miou_clean100=c100,
                             miou_noisy100=nz, **be))
    return pd.DataFrame(rows)


def hardware_within_cell(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS) -> pd.DataFrame:
    """Cells whose analysed runs span two GPU classes, with per-class descriptive means.

    Core models only. A cell is (block arm, model, dataset, condition, level, variant), where the arm is N6 for the matched-lr block,
    A1 for the main grid (no variant) and the variant otherwise. Per class: seeds, n, mean test mIoU (points)
    and, for noisy cells, mean paired drop (points). ``diff_*`` is class A minus class B (names sorted). The
    seeds differ between the classes, so the difference mixes the seed effect with the hardware term.
    """
    p = paired[paired["model"].isin(models)].copy()
    arm = p["arm"].fillna("") if "arm" in p.columns else pd.Series("", index=p.index)
    p["arm_key"] = np.where(arm == "N6 matched lr", "N6", np.where(p["variant"] == "", "A1", p["variant"]))
    rows = []
    for key, g in p.groupby(["arm_key", "model", "dataset", "condition", "level", "variant"], sort=True):
        if g["gpu_name"].nunique() < 2:
            continue
        per = g.groupby("gpu_name")
        names = sorted(per.groups)
        rec = dict(block=key[0], model=key[1], dataset=key[2], condition=key[3], level=key[4], variant=key[5], n=len(g))
        for tag, nm in zip("ab", names[:2]):
            gg = per.get_group(nm)
            rec.update({f"class_{tag}": gpu_short(nm), f"n_{tag}": len(gg),
                        f"seeds_{tag}": ",".join(str(int(s)) for s in sorted(gg["seed"])),
                        f"miou_{tag}": float(100 * gg["miou"].mean()),
                        f"drop_{tag}": float(gg["drop"].mean()) if key[3] != "clean" else np.nan})
        rec["diff_miou"] = rec["miou_a"] - rec["miou_b"]
        rec["diff_drop"] = rec["drop_a"] - rec["drop_b"] if key[3] != "clean" else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def seed_provenance(paired: pd.DataFrame, planned: int = 5) -> pd.DataFrame:
    """Main-grid cells with more than the planned seeds: which seeds, blocks and GPU classes the extra runs come from."""
    rows = []
    for key, g in paired[paired["variant"] == ""].groupby(["model", "dataset", "condition", "level"], sort=True):
        if len(g) <= planned:
            continue
        extra = g[g["seed"] > planned]
        rows.append(dict(model=key[0], dataset=key[1], condition=key[2], level=key[3], n=len(g),
                         extra_seeds=",".join(str(int(s)) for s in sorted(extra["seed"])),
                         extra_blocks=",".join(sorted(set(extra["block"].astype(str)))),
                         extra_gpu=",".join(sorted({gpu_short(x) for x in extra["gpu_name"]}))))
    return pd.DataFrame(rows)


def mixedlm_summary(mixed: pd.DataFrame | None) -> pd.DataFrame:
    """Convergence flag and the L2 condition main effects (against the boundary type) of the mixed model, per dataset (S16)."""
    if mixed is None or mixed.empty:
        return pd.DataFrame(columns=["dataset", "converged", "term", "coef", "se", "p"])
    rows = []
    for ds, g in mixed.groupby("dataset"):
        conv = bool(g["converged"].astype(str).str.lower().eq("true").all())
        for r in g.itertuples():
            term = str(r.term)
            if term.startswith("C(cond)[T.") and ":" not in term:
                rows.append(dict(dataset=ds, converged=conv, term=term.split("T.")[1].rstrip("]").replace("_L2", ""),
                                 coef=float(r.coef), se=float(r.se), p=float(r.p)))
        ses = [x["se"] for x in rows if x["dataset"] == ds]
        usable = conv and bool(ses) and all(np.isfinite(v) and v < 100.0 for v in ses)
        for x in rows:
            if x["dataset"] == ds:
                x["usable"] = usable   # a fit whose standard errors are not finite or exceed 100 points is degenerate
        if not any(x["dataset"] == ds for x in rows):
            rows.append(dict(dataset=ds, converged=conv, term="", coef=np.nan, se=np.nan, p=np.nan))
    return pd.DataFrame(rows)


# -------------------------------------------------------------- C11 ranking


def rank_worst_types(paired: pd.DataFrame, dataset: str, models: tuple[str, ...] = CORE_MODELS,
                     seed: int = 1, level: str = "L2", pooled_sd: float | None = None) -> pd.DataFrame:
    """C11 ranking of the four L2 types for one dataset, most harmful first.

    Score = mean over ``models`` of the seed-``seed`` drop in *clean-val* mIoU
    (``val_drop`` column), in points. Tie rule, one adjacent pass down the ranking: if two
    neighbours are within ``pooled_sd`` points, the one that is worse in more models wins,
    then the one with the larger boundary-mIoU drop (``bdrop`` column). With
    ``pooled_sd=None`` the tie rule is not applied.
    """
    r = _rows(paired, dataset=dataset, seed=seed, level=level, variant="", condition=list(NOISE_TYPES),
              model=list(models))
    vd = r.pivot_table(index="model", columns="condition", values="val_drop").reindex(columns=list(NOISE_TYPES))
    bd = r.pivot_table(index="model", columns="condition", values="bdrop").reindex(columns=list(NOISE_TYPES))
    vd = vd.dropna(how="all")
    score = vd.mean(axis=0, skipna=False)
    order = list(score.sort_values(ascending=False).index)
    if pooled_sd is not None:
        for i in range(len(order) - 1):
            a, b = order[i], order[i + 1]
            if abs(score[a] - score[b]) < pooled_sd:
                votes_a, votes_b = int((vd[a] > vd[b]).sum()), int((vd[b] > vd[a]).sum())
                if votes_a != votes_b:
                    swap = votes_b > votes_a
                else:
                    swap = bd[b].mean() > bd[a].mean()
                if swap:
                    order[i], order[i + 1] = b, a
    return pd.DataFrame({"rank": range(1, len(order) + 1), "condition": order,
                         "score_pts": [float(score[c]) for c in order],
                         "n_models": [int(vd[c].notna().sum()) for c in order]})


# --------------------------------------------------------------------- mixed model


def fit_mixedlm(paired: pd.DataFrame, dataset: str, levels: tuple[str, ...] = ("L2",)) -> pd.DataFrame:
    """Secondary: drop ~ model * cond + (1 | seed) + (1 | model:seed) on one dataset (C8).

    statsmodels MixedLM with seed as the grouping factor and model:seed as a variance
    component: approximate (no Kenward-Roger), label it as such. Main-grid variant only,
    ``levels`` only (default L2: L1 exists only for the two worst types and not for every
    model, which makes the interaction design singular), cond = condition_level. Returns fixed effects with a ``note`` column.
    """
    import statsmodels.formula.api as smf

    d = _rows(paired, dataset=dataset, variant="", level=list(levels))
    d = d[d["condition"] != "clean"].dropna(subset=["drop"]).copy()
    if d["seed"].nunique() < 2 or len(d) < 10:
        raise ValueError(f"too few runs ({len(d)}) or seeds for the mixed model")
    d["cond"] = d["condition"] + "_" + d["level"]
    d["model_seed"] = d["model"] + ":" + d["seed"].astype(int).astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm("drop ~ C(model) * C(cond)", d, groups=d["seed"], re_formula="1",
                          vc_formula={"model_seed": "0 + C(model_seed)"}).fit(reml=True)
    res = pd.DataFrame({"term": fit.fe_params.index, "coef": fit.fe_params.values,
                        "se": fit.bse_fe.values, "p": fit.pvalues[fit.fe_params.index].values})
    res.insert(0, "dataset", dataset)
    res["converged"] = bool(fit.converged)
    res["n_obs"] = int(fit.nobs)
    res["levels"] = ",".join(levels)
    res["var_seed"] = float(fit.cov_re.iloc[0, 0])
    res["var_model_seed"] = float(fit.vcomp[0]) if len(fit.vcomp) else float("nan")
    res["note"] = "approximate: statsmodels MixedLM, no Kenward-Roger df; secondary to paired contrasts"
    return res


# ----------------------------------------------------------------------- report

MODEL_NAME = {"dinov3_sat": "DINOv3-SAT", "dinov3_lvd": "DINOv3-LVD", "dofa_l": "DOFA-L", "terramind_l": "TerraMind-L",
              "resnet50": "ResNet-50"}
DS_NAME = {"burn_scars": "burn_scars", "flair2": "FLAIR-2"}


def fmt(x: Any, nd: int = 1) -> str:
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    if math.isnan(xf):
        return "–"
    if math.isinf(xf):
        return "inf" if xf > 0 else "-inf"
    return f"{xf:.{nd}f}"


def fmt_p(p: Any) -> str:
    try:
        pf = float(p)
    except (TypeError, ValueError):
        return "–"
    if math.isnan(pf):
        return "–"
    return "<0.001" if pf < 0.001 else f"{pf:.3f}"


def md_table(df: pd.DataFrame, cols: list[tuple[str, str, Any]]) -> str:
    """Markdown table; ``cols`` = (column, header, formatter or None)."""
    head = "| " + " | ".join(h for _, h, _ in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c, _, f in cols:
            v = r.get(c, "")
            cells.append(f(v) if f else ("" if (isinstance(v, float) and math.isnan(v)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ci(lo: Any, hi: Any, nd: int = 1) -> str:
    return f"[{fmt(lo, nd)}, {fmt(hi, nd)}]"


def _reading_f1(fam: pd.DataFrame, rc: pd.DataFrame) -> list[str]:
    out = []
    for ds in DATASETS:
        r = fam[(fam.family == "F1") & (fam.dataset == ds) & (fam.test == "primary")]
        if r.empty:
            out.append(f"- F1 on {DS_NAME[ds]}: not testable yet.")
            continue
        r = r.iloc[0]
        tost = fam[(fam.family == "F1") & (fam.dataset == ds) & (fam.test == "TOST")]
        sign = "larger" if r.est > 0 else "smaller"
        sig = "Holm-significant" if bool(r.reject_holm) else "not significant after Holm"
        eq = ""
        if len(tost):
            eq = ("; TOST at +-3 pts: equivalent" if bool(tost.iloc[0].reject_holm)
                  else "; TOST at +-3 pts: equivalence not shown")
        rr = rc[rc.dataset == ds]
        ret = ""
        if len(rr):
            q = rr.iloc[0]
            ret = (f" In retention terms SAT keeps {fmt(q.ret_a * 100)}% and LVD {fmt(q.ret_b * 100)}% of clean mIoU "
                   f"(SAT - LVD = {fmt(q.diff_pts)} pts, 95% CI {ci(q.ci_lo, q.ci_hi)}, n={int(q.n)}).")
        out.append(f"- F1 on {DS_NAME[ds]} (n={int(r.n)} seeds{', PRELIMINARY' if r.n < 5 else ''}): SAT's mean L2 drop is "
                   f"{fmt(abs(r.est))} pts {sign} than LVD's (95% CI {ci(r.ci_lo, r.ci_hi)}; p={fmt_p(r.p_raw)}, "
                   f"Holm p={fmt_p(r.p_holm)}, {sig}{eq}).{ret}")
    return out


def build_report(tables: Path, fam: pd.DataFrame, extra: dict[str, pd.DataFrame], worst: dict[str, str],
                 date: str, mixed: pd.DataFrame | None, mixed_err: list[str], gh: dict[str, Any] | None = None) -> str:
    gh = gh or {}
    cells = pd.read_csv(tables / "cells.csv", keep_default_na=False, na_values=[""])
    cells["variant"] = cells["variant"].fillna("")
    paired = extra["paired"]
    L: list[str] = []
    L.append(f"# Statistics, preliminary ({date})")
    L.append("")
    L.append("Generated by `python -m analysis.stats run` from `results/ours/MANIFEST.csv` via "
             "`results/analysis/tables/`. Every number below is recomputed on each run of this command. "
             "mIoU and drops are in points (0-100); retention is "
             "noisy/clean mIoU per seed, averaged over seeds. CIs are 95% t intervals (df = n - 1) unless stated. "
             "**Anything with n < 5 seeds is preliminary.**")
    L.append("")
    main = cells[cells.variant == ""]
    L.append("## 0. Data status")
    L.append("")
    L.append(f"- Analysed runs: {len(paired)} (probe/timing block Q0 excluded). Cells: {len(cells)}, of which "
             f"{int((cells.n >= 5).sum())} have 5 seeds and {int((cells.n < 5).sum())} have fewer.")
    L.append(f"- Main-grid cells with n < 5: {int((main.n < 5).sum())} of {len(main)}.")
    L.append(f"- Worst L2 type per dataset (C11, from seed-1 clean-val drops, results/decisions/worst_noise.json): "
             + ", ".join(f"{DS_NAME[k]}: {v}" for k, v in worst.items()) + ".")
    L.append("- DINOv3-LVD's main arm runs at lr x1/3 (A2 pick on clean val); every other model at its GB-2 lr. "
             "The LVD clean seed-1 baseline is the A2 lr x1/3 run.")
    L.append("")

    # ---- confirmatory
    L.append("## 1. Confirmatory families (paired t on per-seed contrasts, Holm within family, 2 tests each)")
    L.append("")
    L.append("Contrast = arm A - arm B. F1: Δ_SAT - Δ_LVD (mean of the 4 L2 types). F2: mean(Δ_DOFA, Δ_TM) - Δ_R50. "
             "F3: Δ_frozen - Δ_full at the worst L2 type, mean of SAT/DOFA/TM. F4: mIoU(25% clean) - mIoU(100% noisy, "
             "worst L2), mean of the 5 models (positive = 25% clean labels beat 100% noisy labels). "
             "Welch p is the unpaired sensitivity analysis on the same two arms.")
    L.append("")
    L.append(md_table(fam, [("family", "family", None), ("dataset", "dataset", None), ("test", "test", None),
                            ("n", "n", lambda v: fmt(v, 0)), ("arm_a_mean", "arm A", fmt), ("arm_b_mean", "arm B", fmt),
                            ("est", "A - B", fmt), ("ci_lo", "CI lo", fmt), ("ci_hi", "CI hi", fmt),
                            ("p_raw", "p", fmt_p), ("p_holm", "Holm p", fmt_p), ("welch_p", "Welch p", fmt_p),
                            ("mde_pts", "MDE (pts, this n)", fmt), ("seeds", "seeds", None), ("note", "note", None)]))
    L.append("")
    L.append("Reading (RQ1, F1 + TOST):")
    L.extend(_reading_f1(fam, extra["ret_contrast"]))
    for famname, desc in (("F2", "GFMs (DOFA, TM) vs ResNet-50 drop"), ("F3", "frozen vs full fine-tuning drop"),
                          ("F4", "25% clean vs 100% noisy labels")):
        for ds in DATASETS:
            r = fam[(fam.family == famname) & (fam.dataset == ds)]
            if r.empty:
                continue
            r = r.iloc[0]
            if r.test == "skipped":
                L.append(f"- {famname} ({desc}) on {DS_NAME[ds]}: skipped, {r.note}.")
                continue
            L.append(f"- {famname} ({desc}) on {DS_NAME[ds]}: A - B = {fmt(r.est)} pts, 95% CI {ci(r.ci_lo, r.ci_hi)}, "
                     f"n={int(r.n)}, Holm p={fmt_p(r.p_holm)}"
                     f"{' (PRELIMINARY)' if r.n < 5 else ''}.")
    L.append("")

    # ---- matched lr
    L.append("## 1b. Matched-lr RQ1 (N6, sensitivity analysis, no Holm)")
    L.append("")
    ml = extra.get("matched_lr", pd.DataFrame())
    if ml.empty:
        L.append("No matched-lr runs yet.")
    else:
        L.append(md_table(ml, [("dataset", "dataset", None), ("quantity", "quantity", None), ("contrast", "contrast", None),
                               ("n", "n paired", lambda v: fmt(v, 0)), ("mean_a", "SAT arm", fmt),
                               ("mean_lvd", "LVD x1/3", fmt), ("diff", "SAT - LVD", fmt), ("ci_lo", "CI lo", fmt),
                               ("ci_hi", "CI hi", fmt), ("p_paired", "p", fmt_p), ("welch_p", "Welch p", fmt_p),
                               ("seeds", "seeds", None)]))
        L.append("")
        L.append("Drop in points, retention in points of % of clean mIoU, each the mean of the 4 L2 types per seed. "
                 "The N6 arm (SAT at lr x1/3) pairs every noisy run with the x1/3 clean run of the same seed "
                 "(N6's own, or N1's at seed 1), never with the x1 clean run. The F1-arm row repeats the "
                 "pre-registered SAT x1 comparison on the same footing. F1 itself (section 1) is unchanged.")
    L.append("")

    # ---- power
    L.append("## 2. Power and the N5 rule (variance only)")
    L.append("")
    pw = extra["power"]
    L.append(md_table(pw, [("family", "family", None), ("dataset", "dataset", None), ("n", "n now", lambda v: fmt(v, 0)),
                           ("sd_d", "SD of contrast (pts)", fmt), ("mde_n5", "MDE n=5", fmt), ("mde_n8", "MDE n=8", fmt)]))
    L.append("")
    L.append("Design rule: if the F1 MDE at n=5 exceeds 4 pts, add seeds 6-8 for the DINOv3 pair (N5). "
             "This uses only the SD of the per-seed contrast, never its mean.")
    L.append("")

    # ---- noise types
    L.append("## 3. Which noise type hurts most (H1, H2; exploratory)")
    L.append("")
    tr = extra["type_ranking"]
    L.append(md_table(tr, [("dataset", "dataset", None), ("rank", "rank", lambda v: fmt(v, 0)), ("condition", "type", None),
                           ("mean_drop", "mean drop (pts)", fmt), ("n_models", "models", lambda v: fmt(v, 0)),
                           ("next_type", "vs", None), ("diff_to_next", "paired diff", fmt),
                           ("diff_ci_lo", "CI lo", fmt), ("diff_ci_hi", "CI hi", fmt),
                           ("diff_n", "n (model x seed)", lambda v: fmt(v, 0))]))
    L.append("")
    L.append("Mean drop = mean over models of the cell-mean drop at L2. The paired difference uses (model, seed) "
             "units that have both types. H1 (shift is most harmful) is supported only if shift ranks first "
             "with a CI > 0 against rank 2.")
    L.append("")

    # ---- dataset sensitivity
    L.append("## 4. FLAIR-2 vs burn_scars sensitivity (mean over the 4 L2 types)")
    L.append("")
    dsn = extra["dataset_sens"]
    L.append(md_table(dsn, [("model", "model", None), ("drop_burn_scars", "drop burn", fmt), ("drop_flair2", "drop FLAIR", fmt),
                            ("ret_burn_scars", "ret burn", lambda v: fmt(100 * v)), ("ret_flair2", "ret FLAIR", lambda v: fmt(100 * v)),
                            ("ret_diff_flair_minus_burn_pts", "ret FLAIR - burn (pts)", fmt), ("ci_lo", "CI lo", fmt),
                            ("ci_hi", "CI hi", fmt), ("n", "n", lambda v: fmt(v, 0))]))
    L.append("")
    L.append("Retention is in % of clean mIoU. Raw drops are not comparable across datasets: the clean mIoU levels "
             "differ (≈75-88 on burn_scars, ≈40-52 on FLAIR-2). Retention is the fairer comparison.")
    L.append("")

    # ---- between model
    L.append("## 5. Between-model contrasts per L2 type (exploratory)")
    L.append("")
    bm = extra["between"]
    key = bm[((bm.model_a == "dinov3_sat") & (bm.model_b == "dinov3_lvd"))
             | (bm.model_b == "resnet50")]
    L.append(md_table(key, [("dataset", "dataset", None), ("condition", "type", None), ("model_a", "A", None),
                            ("model_b", "B", None), ("drop_a", "drop A", fmt), ("drop_b", "drop B", fmt),
                            ("diff", "A - B (paired)", fmt), ("ci_lo", "CI lo", fmt), ("ci_hi", "CI hi", fmt),
                            ("n_paired", "n", lambda v: fmt(v, 0)), ("p_paired", "p paired", fmt_p),
                            ("welch_p", "Welch p", fmt_p)]))
    L.append("")
    L.append("All model pairs are in `tables/stats_between_models.csv`. These p-values are not corrected for "
             "multiplicity. They are exploratory only.")
    L.append("")

    # ---- ablations
    L.append("## 6. Ablations (exploratory)")
    L.append("")
    ab = extra["ablations"]
    L.append(md_table(ab, [("arm", "arm", None), ("model", "model", None), ("dataset", "dataset", None),
                           ("condition", "cond", None), ("variant", "variant", None), ("n", "n", lambda v: fmt(v, 0)),
                           ("miou_mean", "mIoU", fmt), ("miou_ci", "±CI", fmt), ("ref_miou", "reference mIoU", fmt),
                           ("ref", "reference", None), ("drop_mean", "drop", fmt), ("ref_drop", "ref drop", fmt)]))
    L.append("")

    # ---- lr
    L.append("## 7. Learning-rate probes (clean seed 1)")
    L.append("")
    lr = extra["lr"]
    L.append(md_table(lr, [("model", "model", None), ("dataset", "dataset", None), ("job_id", "job", None),
                           ("variant", "variant ('' = main arm)", None), ("val_miou_clean_at_best", "clean val mIoU", fmt),
                           ("miou", "test mIoU", fmt)]))
    L.append("")

    # ---- anomalies
    L.append("## 8. Anomalies")
    L.append("")
    an = extra["anomalies"]
    if an.empty:
        L.append("None flagged.")
    else:
        L.append(md_table(an, [("kind", "kind", None), ("job_id", "job", None), ("model", "model", None),
                               ("dataset", "dataset", None), ("condition", "cond", None), ("variant", "variant", None),
                               ("seed", "seed", lambda v: fmt(v, 0)), ("miou", "mIoU", fmt),
                               ("cell_median_others", "median other seeds", fmt), ("deviation", "deviation", fmt),
                               ("best_epoch", "best epoch", lambda v: fmt(v, 0)),
                               ("minority_iou", "burn-class IoU", lambda v: fmt(v, 3))]))
    L.append("")
    L.append("Outlier rule: |mIoU - median of the other seeds| > max(8 pts, 3.5 x 1.4826 x MAD). Seed = noise "
             "realisation, so the same seed across models shares the corrupted mask.")
    L.append("")

    # ---- realisations
    L.append("## 8b. Noise-realisation severity (seed = realisation)")
    L.append("")
    rs = extra.get("realisations", pd.DataFrame())
    if rs.empty:
        L.append("Calibration files not found.")
    else:
        L.append(md_table(rs, [("dataset", "dataset", None), ("condition", "type", None), ("target", "target", fmt),
                               *[(f"label_miou_r{k}", f"r{k}", fmt) for k in range(1, 6)],
                               ("range_r1_5", "range r1-5", fmt), ("outside_tol_r1_5", "outside ±1 pt", None),
                               ("slope_drop_per_label_pt", "drop slope (pts per label pt)", lambda v: fmt(v, 2)),
                               ("seeds_used", "seeds with runs", None)]))
        L.append("")
        L.append("Label mIoU of the corrupted training mask against the clean mask (calibration JSON, train split), "
                 "in points. Calibration bisected the knob on realisation 1 only (target 70, tolerance 1 pt), so other "
                 "realisations can be milder or harsher. A negative slope means harsher realisations (lower label "
                 "mIoU) cause larger drops; the slope is fitted on drops centred per model and only where the r1-r5 "
                 "range is at least 2 pts (otherwise it is noise).")
    L.append("")

    # ---- requests
    L.append("## 8c. Calibration sensitivity, break-even, winner's curse, memorisation, compute")
    L.append("")
    fr = extra.get("flip_rank", pd.DataFrame())
    if len(fr):
        L.append(md_table(fr, [("dataset", "dataset", None), ("condition", "type", None),
                               ("common_flip_pct", "common flip %", lambda v: fmt(v, 2)),
                               ("drop_at_common", "drop at common rate", fmt), ("rank_common", "rank there", lambda v: fmt(v, 0)),
                               ("drop_at_l2", "drop at L2", fmt), ("rank_l2", "rank at L2", lambda v: fmt(v, 0)),
                               ("n_models", "models", lambda v: fmt(v, 0))]))
        L.append("")
        L.append("Drop interpolated linearly along the flip rate through (0, 0), L1 and L2 per model x type (cell "
                 "means), at the smallest L2 flip rate of the four types. Flip rates are the mean over realisations 1-5.")
        L.append("")
    be = extra.get("break_even", pd.DataFrame())
    if len(be):
        L.append(md_table(be, [("dataset", "dataset", None), ("worst", "worst L2", None),
                               ("miou_clean25", "25% clean", fmt), ("miou_clean100", "100% clean", fmt),
                               ("miou_noisy100", "100% noisy", fmt), ("f_star", "f*", lambda v: fmt(v, 3)),
                               ("ratio", "break-even ratio 1/f*", lambda v: fmt(v, 2)), ("extrapolated", "extrapolated", None)]))
        L.append("")
        L.append("Model-mean mIoU. f* is the clean fraction whose log-linearly interpolated clean mIoU equals the "
                 "100%-noisy mIoU. f* < 0.25 is an extrapolation (25% clean beats 100% noisy).")
        L.append("")
    wc = extra.get("winners_curse", pd.DataFrame())
    if len(wc):
        L.append(md_table(wc, [("arm", "contrast", None), ("dataset", "dataset", None), ("subset", "seeds", None),
                               ("n", "n", lambda v: fmt(v, 0)), ("est", "estimate", fmt), ("ci_lo", "CI lo", fmt),
                               ("ci_hi", "CI hi", fmt)]))
        L.append("")
        L.append("Winner's curse check: the worst type was picked on seed 1, so each ablation contrast is "
                 "recomputed on seeds 2-5. A3 = F3, A4 = F4, A5/A6 = ablation drop - main drop, N6 = SAT x1/3 drop - "
                 "SAT x1 drop (4 L2 types).")
        L.append("")
    mm_ = extra.get("memorisation", pd.DataFrame())
    if len(mm_):
        L.append(md_table(mm_, [("dataset", "dataset", None), ("model", "model", None), ("condition", "type", None),
                                ("n", "n", lambda v: fmt(v, 0)), ("mem_rate", "memorisation %", fmt)]
                          + [(c, c.replace("class_", "class "), fmt) for c in mm_.columns if c.startswith("class_")]))
        L.append("")
    L.append(f"Collapsed burn_scars runs (burn-class IoU < 0.15): {len(extra.get('collapsed', []))}. "
             + (f"Compute: {fmt(gh.get('gpu_hours_all'))} GPU-hours over {gh.get('n_runs_all')} finished run dirs, "
                f"{fmt(gh.get('gpu_hours_core'))} in core blocks ({gh.get('n_runs_core')} runs), summed per-run wall time."
                if gh else ""))
    L.append("")

    # ---- mixed model
    L.append("## 9. Linear mixed model (secondary, C8)")
    L.append("")
    if mixed is not None and len(mixed):
        for ds, g in mixed.groupby("dataset"):
            g0 = g.iloc[0]
            L.append(f"- {DS_NAME.get(ds, ds)}: converged={g0.converged}, var(seed)={fmt(g0.var_seed, 2)}, "
                     f"var(model:seed)={fmt(g0.var_model_seed, 2)}, {len(g)} fixed effects, "
                     f"{int(g0.n_obs)} runs. {g0.note}. Full table: `tables/mixedlm.csv`.")
    for e in mixed_err:
        L.append(f"- {e}")
    L.append("")
    L.append("Model: `drop ~ C(model) * C(cond) + (1 | seed) + (1 | model:seed)` per dataset, main grid, "
             "cond = type_level. statsmodels MixedLM is approximate (no Kenward-Roger df). The confirmatory "
             "evidence is section 1.")
    L.append("")
    L += treatment_section(extra)
    return "\n".join(L) + "\n"


def treatment_headlines(extra: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The headline contrast of every later block and extension dataset, one row each (block, dataset, contrast,
    CONTRAST_COLS values): H5 per decoder head and the head pairs (N7, N9, N10, N11, N15; stats_decoder.csv), H6 and RQ1
    at both rates (N8, stats_matched_lr_all.csv), LR - L2, N6 and F2 at LR (N12, stats_lr_level.csv), F1 / F2 on seeds
    1-5 and on every seed (N5 / N13, stats_seed_extension.csv), loss minus cross-entropy and the clean cost (N14,
    stats_mitigation.csv), and per D dataset F1, F2, N6, RQ1 at x1, H5 and the real-label drop (stats_extension.csv).
    Rows with n = 0 are blocks or arms that have not run."""
    spec: list[tuple[str, str, str, str | None]] = []   # (block, extra key, contrast, model or None)
    for _impl, block, _sfx, label in DECODERS:
        spec.append((block, "decoder", "H5 decoder" if label == "SegFormer" else f"H5 decoder [{label}]", "all"))
    for impl_a, _impl_b, _stem, name in DECODER_PAIRS:
        spec.append(({i: b for i, b, _s, _l in DECODERS}.get(impl_a, ""), "decoder", name, "all"))
    for c in ("F2 at x1/3", "F2 at x1", "RQ1 at x1", "RQ1 at x1/3"):
        spec.append(("N8", "matched_lr_all", c, None))
    for c, mod in (("LR - L2", "all"), ("N6 at LR", None), ("F2 at LR", None)):
        spec.append(("N12", "lr_level", c, mod))
    for c in ("F1 seeds 1-5", "F1 all seeds", "F2 seeds 1-5", "F2 all seeds"):
        spec.append(("N5/N13", "seed_extension", c, None))
    for loss, _stem, _label in MITIGATION_LOSSES:
        spec += [("N14", "mitigation", f"mitigation {loss}", "all"), ("N14", "mitigation", f"clean cost {loss}", "all")]
    rows: list[dict[str, Any]] = []
    for block, key, contrast, model in spec:
        df = extra.get(key, pd.DataFrame())
        sub = df[df.contrast == contrast] if len(df) else df
        if model is not None and len(sub):
            sub = sub[sub.model.astype(str) == model]
        for _, r in sub.iterrows():
            rows.append(dict(block=block, **{c: r.get(c) for c in CONTRAST_COLS}))
    ext = extra.get("extension", pd.DataFrame())
    for block, ds, *_rest in EXT_DATASETS:
        for c, model in (("F1", None), ("F2", None), ("N6", None), ("RQ1 at x1", None), ("H5", "all"), ("real drop", "all")):
            sub = ext[(ext.dataset == ds) & (ext.contrast == c)] if len(ext) else ext
            if model is not None and len(sub):
                sub = sub[sub.model.astype(str) == model]
            for _, r in sub.iterrows():
                rows.append(dict(block=block, **{k: r.get(k) for k in CONTRAST_COLS}))
    return pd.DataFrame(rows, columns=["block", *CONTRAST_COLS])


def treatment_section(extra: dict[str, pd.DataFrame]) -> list[str]:
    """Section 10 of the statistics report: treatment_headlines with n > 0, and the blocks with no run yet."""
    h = treatment_headlines(extra)
    L = ["## 10. Later blocks (N7-N15) and extension datasets (D1-D7)", ""]
    ran = h[h["n"].fillna(0).astype(float) > 0] if len(h) else h
    if ran.empty:
        L.append("No later or extension run is paired yet.")
    else:
        L.append(md_table(ran, [("block", "block", None), ("dataset", "dataset", None), ("contrast", "contrast", None),
                                ("model", "model", None), ("n", "n", lambda v: fmt(v, 0)), ("est", "estimate", fmt),
                                ("ci_lo", "CI lo", fmt), ("ci_hi", "CI hi", fmt), ("p_holm", "Holm p", fmt_p),
                                ("tost_equivalent", "TOST +-3", lambda v: "equivalent" if str(v).lower() == "true" else "not shown"),
                                ("mde_pts", "MDE", fmt), ("note", "note", None)]))
    none = sorted(set(h["block"]) - set(ran["block"])) if len(h) else []
    L.append("")
    if none:
        L.append("No paired run yet: " + ", ".join(none) + ".")
        L.append("")
    L.append("Drops in points, every noisy run paired with the clean run of its own setup (decoder head, loss, training "
             "subset, learning rate). Holm p is over the datasets of a contrast (two core datasets, or the extension "
             "datasets that test it); n < 5 is PRELIMINARY. Full tables: `tables/stats_decoder.csv`, "
             "`stats_matched_lr_all.csv`, `stats_lr_level.csv`, `stats_seed_extension.csv`, `stats_mitigation.csv`, "
             "`stats_extension.csv`.")
    L.append("")
    return L


def power_table(fam: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in fam[fam.test == "primary"].itertuples():
        sd = float(r.sd)
        rows.append(dict(family=r.family, dataset=r.dataset, n=r.n, sd_d=sd,
                         mde_n5=mde_paired(sd, 5) if np.isfinite(sd) else float("nan"),
                         mde_n8=mde_paired(sd, 8) if np.isfinite(sd) else float("nan")))
    return pd.DataFrame(rows)


# Blocks whose cells have their own contrasts (decoder_contrast, lr_level_contrast, seed_extension, mitigation_contrast,
# extension_contrasts) and never enter the ablation table: the later blocks other than the matched-rate arms N6 / N8
# and the D blocks (their mlr arm, the realcov REAL arm and its clean baseline, the decoder sub-block).
OWN_CONTRAST_BLOCKS = frozenset({"N7", "N9", "N10", "N11", "N12", "N13", "N14", "N15", *(b for b, *_ in EXT_DATASETS)})


def _arm_of_blocks(blocks: Any, model: str, variant: str) -> str:
    """constants.MATCHED_ARMS arm of a cells.csv cell (its comma-separated ``blocks``), as aggregate.matched_arm decides it
    for a run: by block (the arm's block or a block it reuses), never by the lr_mult value alone."""
    bs = {b for b in str(blocks).split(",") if b and b != "nan"}
    for arm in MATCHED_ARMS:
        if model == arm["model"] and variant == arm["variant"] and bs & ({arm["block"]} | set(arm["reused_blocks"])):
            return str(arm["arm"])
    return ""


def ablation_table(cells: pd.DataFrame, worst: dict[str, str]) -> pd.DataFrame:
    """One row per ablation cell with the matching main-grid reference cell.

    Arms by variant and block: A3 frozen, A4 25 % clean (train_subset other than the D-block 'realcov' tiles), A5, A6,
    N4 / A7 RGB, the matched-rate arms N6 (SAT x1/3) and N8 (LVD x1, DOFA-L / TerraMind-L / ResNet-50 x1/3) by block
    (aggregate.matched_arm: the N1 / N2 runs they reuse included; the reference is the main arm at the other rate), and
    'N2 noisy lr' for N2's own noisy-lr cells only (SAT x3, LVD x1/9). Cells of OWN_CONTRAST_BLOCKS are left out."""
    rows = []

    def ref(m, ds, cond, level):
        r = cells[(cells.model == m) & (cells.dataset == ds) & (cells.condition == cond) & (cells.level == level)
                  & (cells.variant == "")]
        return r.iloc[0] if len(r) else None

    for r in cells[cells.variant != ""].itertuples():
        v = r.variant
        blocks = {b for b in str(r.blocks).split(",") if b and b != "nan"}
        if blocks & OWN_CONTRAST_BLOCKS:
            continue
        mlr = _arm_of_blocks(r.blocks, r.model, v)
        if v.startswith("frozen_encoder"):
            arm = "A3 frozen"
        elif v.startswith("train_subset") and v != "train_subset=realcov":
            arm = "A4 25% clean"
        elif v.startswith("val_labels"):
            arm = "A5 clean val"
        elif v.startswith("init=random"):
            arm = "A6 random init"
        elif v.startswith("bands=rgb"):
            arm = "N4/A7 RGB only"
        elif mlr in ("N6 matched lr", "N8 matched lr"):
            arm = mlr  # by block (N6 / N8 or the N1 / N2 / A1 runs they reuse), not by lr_mult
        elif v.startswith("lr_mult") and r.condition != "clean" and "N2" in blocks and not mlr:
            arm = "N2 noisy lr"
        else:
            continue
        if arm == "A4 25% clean" and ds_ok(worst, r.dataset):
            rr = ref(r.model, r.dataset, worst[r.dataset], "L2")
            refname = f"100% noisy, {worst[r.dataset]} L2"
        else:
            rr = ref(r.model, r.dataset, r.condition, r.level)
            refname = "main grid, same cell"
        rows.append(dict(arm=arm, model=r.model, dataset=r.dataset, condition=r.condition, level=r.level, variant=v,
                         n=r.n, miou_mean=r.miou_mean, miou_ci=r.miou_ci, drop_mean=r.drop_mean,
                         ref=refname, ref_miou=rr.miou_mean if rr is not None else float("nan"),
                         ref_drop=rr.drop_mean if rr is not None else float("nan"),
                         ref_n=rr.n if rr is not None else 0))
    cols = ["arm", "model", "dataset", "condition", "level", "variant", "n", "miou_mean", "miou_ci", "drop_mean", "ref",
            "ref_miou", "ref_drop", "ref_n"]
    return pd.DataFrame(rows, columns=cols).sort_values(["arm", "dataset", "model"]).reset_index(drop=True)


def ds_ok(worst: dict[str, str], ds: str) -> bool:
    return ds in worst and bool(worst[ds])


def load_worst(path: Path) -> dict[str, str]:
    """{"burn_scars": "coarse", ...} from a plain map or from results/decisions/worst_noise.json (ranking[0])."""
    d = json.loads(path.read_text())
    out = {}
    for ds, v in d.items():
        if isinstance(v, str):
            out[ds] = v
        elif isinstance(v, dict) and v.get("ranking"):
            out[ds] = v["ranking"][0]
    return out


def summary_dict(fam: pd.DataFrame, extra: dict[str, pd.DataFrame], worst: dict[str, str]) -> dict[str, Any]:
    """Headline numbers (JSON-safe)."""
    def clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    out = {"worst": worst,
           "families": fam.to_dict("records"),
           "ret_contrast": extra["ret_contrast"].to_dict("records"),
           "type_ranking": extra["type_ranking"].to_dict("records"),
           "dataset_sens": extra["dataset_sens"].to_dict("records"),
           "power": extra["power"].to_dict("records"),
           "anomalies": extra["anomalies"].to_dict("records"),
           "lr": extra["lr"].to_dict("records"),
           "realisations": extra["realisations"].to_dict("records"),
           "matched_lr": extra["matched_lr"].to_dict("records"),
           **{k: extra[k].to_dict("records") for k in ("flip_rank", "break_even", "winners_curse", "memorisation",
                                                      "collapsed", "within", "type_ranking_l1", "boundary_drop",
                                                      "perclass_drop_flair", "omission_adjusted", "collapsed_sens",
                                                      "break_even_detail", "hardware_mix", "seed_provenance",
                                                      "mixedlm", "stretch", "type_ranking_seed", "hardware_s3",
                                                      "collapsed_ext", "otsu_quality", "extra_contrasts", "decoder",
                                                      "matched_lr_all", "lr_level", "seed_extension", "mitigation",
                                                      "extension", "collapsed_treatment", "margin_sensitivity",
                                                      "hardware_control", "hardware_duplicates", "real_interp",
                                                      "rank_agreement", "rank_points", "real_matched_lm",
                                                      "hardware_replicates", "operator_variants", "n19_points", "rank_nine",
                                                      "n19_contrasts", "n20_depth", "n20_layers", "n20_region",
                                                      "n20_repro", "n20_design") if k in extra}}
    return clean(out)


# ----------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rk = sub.add_parser("rank", help="C11 worst-type ranking from seed-1 clean-val drops")
    rk.add_argument("--tables", type=Path, default=Path("results/analysis/tables"))
    rk.add_argument("--pooled-sd", type=float, default=None, help="tie-rule threshold in points")
    rk.add_argument("--out", type=Path, default=None, help="default: <tables>/ranking.json")
    rn = sub.add_parser("run", help="F1-F4 families, TOST, Welch, exploratory tier, mixed model, markdown report")
    rn.add_argument("--tables", type=Path, default=Path("results/analysis/tables"))
    rn.add_argument("--worst", type=Path, default=Path("results/decisions/worst_noise.json"),
                    help='JSON {"burn_scars": "coarse", ...} or the decisions file (ranking[0] per dataset)')
    rn.add_argument("--report", type=Path, default=None, help="markdown report (default: <tables>/../stats_<date>.md)")
    rn.add_argument("--date", default=None, help="date stamp for the report name (default: today)")
    rn.add_argument("--calib", type=Path, default=Path("configs/noise"), help="calibration_<dataset>.json directory")
    rn.add_argument("--manifest", type=Path, default=Path("results/ours/MANIFEST.csv"), help="for GPU-hours")
    rn.add_argument("--min-n", type=int, default=3, help="smallest n at which a family test is run")
    rn.add_argument("--no-mixed", action="store_true")
    args = ap.parse_args(argv)
    paired = pd.read_csv(args.tables / "paired.csv", keep_default_na=False, na_values=[""])
    paired["variant"] = paired["variant"].fillna("")
    if args.cmd == "rank":
        out = {ds: rank_worst_types(paired, ds, pooled_sd=args.pooled_sd).to_dict("records") for ds in DATASETS}
        path = args.out or args.tables / "ranking.json"
        path.write_text(json.dumps(out, indent=2))
        print(f"wrote {path}")
        return
    import datetime as _dt

    date = args.date or _dt.date.today().isoformat()
    worst = load_worst(args.worst)
    fam = run_families(paired, worst, min_n=args.min_n)
    fam.to_csv(args.tables / "stats.csv", index=False)
    cells = pd.read_csv(args.tables / "cells.csv", keep_default_na=False, na_values=[""])
    cells["variant"] = cells["variant"].fillna("")
    extra = {
        "paired": paired,
        "ret_contrast": retention_contrast(paired, "dinov3_sat", "dinov3_lvd"),
        "within": within_model_tests(paired),
        "between": between_model_tests(paired),
        "type_ranking": type_ranking(paired),
        "dataset_sens": dataset_sensitivity(paired),
        "anomalies": seed_anomalies(paired),
        "lr": lr_sensitivity(paired),
        "power": power_table(fam),
        "ablations": ablation_table(cells, worst),
        "realisations": realisation_severity(paired, args.calib),
        "matched_lr": matched_lr_contrast(paired),
        "flip_rank": flip_rate_ranking(cells, args.calib),
        "break_even": break_even_table(cells, worst),
        "winners_curse": winners_curse(paired, worst),
        "memorisation": memorisation_summary(paired, worst),
        "collapsed": collapsed_runs(original_design(paired)),
        "collapsed_treatment": collapsed_runs(paired.drop(original_design(paired).index)),
        "type_ranking_l1": type_ranking(paired, level="L1"),
        "boundary_drop": boundary_drop_by_type(paired),
        "perclass_drop_flair": perclass_drop_flair(paired),
        "omission_adjusted": omission_adjusted(paired, args.calib, worst),
        "collapsed_sens": collapsed_sensitivity(paired, worst),
        "break_even_detail": break_even_detail(cells, paired, worst),
        "hardware_mix": hardware_within_cell(original_design(paired)),
        "seed_provenance": seed_provenance(paired),
        "stretch": stretch_contrasts(paired, worst),
        "type_ranking_seed": type_ranking_seed_unit(paired, args.calib),
        "hardware_s3": hardware_cells_by_class(paired),
        "collapsed_ext": collapsed_runs(paired, models=EXT_MODELS),
        "otsu_quality": otsu_label_quality(),
        "extra_contrasts": extra_contrasts(paired, worst),
        "decoder": decoder_contrast(paired),               # N7, N9 / N10, N11 / N15: stats_decoder.csv
        "matched_lr_all": matched_rate_all(paired),        # N8: stats_matched_lr_all.csv
        "lr_level": lr_level_contrast(paired),             # N12: stats_lr_level.csv
        "seed_extension": seed_extension(paired),          # N5 / N13: stats_seed_extension.csv
        "mitigation": mitigation_contrast(paired),         # N14: stats_mitigation.csv
        "extension": extension_contrasts(paired),          # D1..D7: stats_extension.csv
    }
    # margin sensitivity, hardware control, H7 by interpolation and the rank
    # agreement of clean and noisy mIoU, all from the runs and tables above (analysis/robustness.py)
    from . import robustness as _rv
    extra.update(_rv.run_all(paired, fam, extra, args.manifest, args.calib))
    # later blocks N16 / N17 / N18 (analysis/later_blocks.py): the N16 and N18 runs come from paired_later.csv
    # (aggregate.split_later keeps them out of ``paired``), the N17 replicates from the manifest
    from . import later_blocks as _rb
    extra.update(_rb.run_all(paired, _rb.read_later(args.tables), args.manifest, args.calib))
    # block N19 (analysis/encoder_extension.py): the extension encoders on the extension datasets, read from
    # paired_later.csv next to the D-block runs of the core models in ``paired``. New tables only.
    from . import encoder_extension as _rn
    extra.update(_rn.run_all(paired, _rb.read_later(args.tables)))
    # block N20 (analysis/layer_ablation_stats.py): the layer ablation, read from paired_later.csv, from the existing
    # all-trainable runs in ``paired`` that configs/later/n20_cells.json names, and from metrics.json["layer_diag"] of the
    # analysed N20 runs of the manifest. New tables only.
    from . import layer_ablation_stats as _r20
    extra.update(_r20.run_all(paired, _rb.read_later(args.tables), args.manifest))
    gh = gpu_hours(args.manifest)
    for name, fn in (("ret_contrast", "stats_f1_retention"), ("within", "stats_within_model"),
                     ("between", "stats_between_models"), ("type_ranking", "stats_type_ranking"),
                     ("dataset_sens", "stats_dataset_sensitivity"), ("anomalies", "stats_anomalies"),
                     ("lr", "stats_lr_probes"), ("power", "stats_power"), ("ablations", "stats_ablations"),
                     ("realisations", "stats_realisations"), ("matched_lr", "stats_matched_lr"),
                     ("flip_rank", "stats_flip_rank"), ("break_even", "stats_break_even"),
                     ("winners_curse", "stats_winners_curse"), ("memorisation", "stats_memorisation"),
                     ("collapsed", "stats_collapsed"), ("collapsed_treatment", "stats_collapsed_treatment"),
                     ("type_ranking_l1", "stats_type_ranking_l1"),
                     ("boundary_drop", "stats_boundary_drop"), ("perclass_drop_flair", "stats_perclass_drop_flair"),
                     ("omission_adjusted", "stats_omission_adjusted"), ("collapsed_sens", "stats_collapsed_sensitivity"),
                     ("break_even_detail", "stats_break_even_detail"), ("hardware_mix", "stats_hardware_mix"),
                     ("seed_provenance", "stats_seed_provenance"), ("stretch", "stats_stretch"),
                     ("type_ranking_seed", "stats_type_ranking_seed"), ("hardware_s3", "stats_hardware_s3"),
                     ("collapsed_ext", "stats_collapsed_ext"), ("otsu_quality", "stats_otsu_quality"),
                     ("extra_contrasts", "stats_extra_contrasts"), ("decoder", "stats_decoder"),
                     ("matched_lr_all", "stats_matched_lr_all"), ("lr_level", "stats_lr_level"),
                     ("seed_extension", "stats_seed_extension"), ("mitigation", "stats_mitigation"),
                     ("extension", "stats_extension"), ("margin_sensitivity", "stats_margin_sensitivity"),
                     ("hardware_control", "stats_hardware_control"), ("hardware_duplicates", "stats_hardware_duplicates"),
                     ("real_interp", "stats_real_interp"), ("rank_agreement", "stats_rank_agreement"),
                     ("rank_points", "stats_rank_points"), ("real_matched_lm", "stats_real_matched_lm"),
                     ("hardware_replicates", "stats_hardware_replicates"), ("operator_variants", "stats_operator_variants"),
                     *_rn.TABLE_FILES.items(), *_r20.TABLE_FILES.items()):
        extra[name].to_csv(args.tables / f"{fn}.csv", index=False)
    mixed, errs = None, []
    if not args.no_mixed:
        parts = []
        for ds in DATASETS:
            try:
                parts.append(fit_mixedlm(paired, ds))
            except Exception as e:  # noqa: BLE001 - report and continue; secondary analysis
                errs.append(f"mixed model on {ds} failed: {type(e).__name__}: {e}")
        if parts:
            mixed = pd.concat(parts)
            mixed.to_csv(args.tables / "mixedlm.csv", index=False)
    extra["mixedlm"] = mixedlm_summary(mixed)
    extra["mixedlm"].to_csv(args.tables / "stats_mixedlm_summary.csv", index=False)
    summ = summary_dict(fam, extra, worst)
    summ["gpu_hours"] = gh
    (args.tables / "summary.json").write_text(json.dumps(summ, indent=1))
    report = args.report or args.tables.parent / f"stats_{date}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(build_report(args.tables, fam, extra, worst, date, mixed, errs, gh))
    print(f"wrote {args.tables / 'stats.csv'} ({len(fam)} rows), exploratory tables, {report}")


if __name__ == "__main__":
    main()
