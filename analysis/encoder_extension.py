"""Statistics of block N19: the four extension encoders (constants.N19_MODELS) on the
seven extension datasets (constants.N19_DATASETS) with each dataset's D-block design. One function per table, ``run_all``
for ``analysis.stats run``. Nothing here trains or touches a GPU.

  encoder_points   per extension dataset and encoder (five core models from the D block, four from N19): clean test
                   mIoU, mean L2 test mIoU and their difference over the seeds that have all four types, with the pair
                   flag                                                                    -> stats_n19_points.csv
  rank_nine        rank agreement of clean and mean L2 test mIoU over the nine encoders of a dataset (Spearman's rho,
                   Kendall's tau-b, the seed bootstrap interval and the permutation p of robustness.rank_agreement),
                   over all nine and over the encoders whose pair is not flagged out of domain, and pooled over the
                   nine segmentation datasets                                              -> stats_rank_nine.csv
  n19_contrasts    the four extension-encoder contrasts of the core datasets (stats.stretch_contrasts) per extension
                   dataset: mean L2 drop of the extension encoder minus that of its reference, paired by seed, with
                   the pair flag                                                           -> stats_n19_contrasts.csv

Where the runs come from. N19 is analysed and paired by aggregate.paired_table, but its rows live in paired_later.csv,
never in paired.csv (aggregate.split_later), so they reach no other statistic. The core models come from paired.csv
(the D blocks, main arm, variant ''). Pair flags (constants.n19_pair_flags) cover the N19 pairs only: a core model has no
flag and always counts.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import robustness as RV
from . import stats as ST
from .constants import (CORE_MODELS, DATASET_SHORT, DATASETS, EXT_DATASETS, N19_BLOCK, N19_DATASETS, N19_MODELS, NOISE_TYPES,
                        PLANNED_SEEDS, n19_pair_flags)

N19 = N19_BLOCK
EXT_BLOCK = {ds: block for block, ds, *_ in EXT_DATASETS}
EXT_TOK = {ds: tok for _b, ds, tok, *_ in EXT_DATASETS}
N19_VARIANT = {m: ST.STRETCH[m] for m in N19_MODELS}                 # vitl_random runs under init=random
NINE = (*((m, "") for m in CORE_MODELS), *N19_VARIANT.items())      # (model, main variant), table and figure order
OUT_OF_DOMAIN, NO_PRETRAINING = "out_of_domain", "no_pretraining"
SUBSETS = ("all", "in_domain")                                       # every encoder / without the out-of-domain pairs
# The contrasts of stats.stretch_contrasts on the core datasets: (row key, extension encoder, reference)
CONTRASTS = (("S3-drop-DOFA", "prithvi_300m_tl", "dofa_l"), ("S4-drop-RN", "resnet50_ssl4eo", "resnet50"),
             ("S5-drop-SAT", "vitl_random", "dinov3_sat"), ("S6-drop-SAT", "dinov3_convnext_l", "dinov3_sat"))
# Pair groups of the counts: in-domain or partial bands, out of domain, and the random-init control (no pretraining)
GROUPS = (("InDom", ("in_domain", "partial_bands")), ("OutDom", (OUT_OF_DOMAIN,)), ("NoPre", (NO_PRETRAINING,)))


def n19_rows(later: pd.DataFrame | None) -> pd.DataFrame:
    """The N19 rows of paired_later.csv (empty frame without the file or the block)."""
    if later is None or not len(later) or "block" not in later.columns:
        return pd.DataFrame(columns=["model", "dataset", "condition", "level", "seed", "variant", "miou", "clean_miou", "drop", "block"])
    r = later[later["block"].astype(str) == N19].copy()
    r["variant"] = r["variant"].fillna("") if "variant" in r.columns else ""
    return r


def _seed_points(df: pd.DataFrame, dataset: str, encoders: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    """robustness.seed_points for a given encoder list: per encoder and seed the clean test mIoU and the mean noisy test
    mIoU over the four types at L2, in points. A seed counts when all four noisy runs and their clean baseline exist."""
    rows = []
    for model, variant in encoders:
        r = df[(df["model"] == model) & (df["dataset"] == dataset) & (df["variant"] == variant) & (df["level"] == "L2")
               & df["condition"].isin(list(NOISE_TYPES))].dropna(subset=["miou", "clean_miou"]) if len(df) else df
        if not len(r):
            continue
        w = r.pivot_table(index="seed", columns="condition", values="miou", aggfunc="first").reindex(columns=list(NOISE_TYPES)).dropna()
        c = r.groupby("seed")["clean_miou"].first()
        for s in w.index:
            rows.append(dict(dataset=dataset, model=model, variant=variant, seed=int(s), clean=100.0 * float(c[s]),
                             noisy=100.0 * float(w.loc[s].mean())))
    return pd.DataFrame(rows, columns=["dataset", "model", "variant", "seed", "clean", "noisy"])


def seed_points(paired: pd.DataFrame, later: pd.DataFrame | None, dataset: str) -> pd.DataFrame:
    """Seed points of the nine encoders on ``dataset``, in the order of NINE. On an extension dataset the core models
    come from ``paired`` (D block) and the extension encoders from the N19 rows of ``later``. On a core dataset all nine
    come from ``paired`` (A1 and S3 to S6), exactly the points of robustness.rank_agreement."""
    if dataset in DATASETS:
        return RV.seed_points(paired, dataset)
    core = _seed_points(paired, dataset, NINE[:len(CORE_MODELS)])
    ext = _seed_points(n19_rows(later), dataset, NINE[len(CORE_MODELS):])
    return pd.concat([core, ext], ignore_index=True)


# ------------------------------------------------------------------ per-encoder values (table and figure)
POINT_COLS = ["dataset", "model", "variant", "block", "flag", "n_seeds", "clean", "noisy", "drop"]


def encoder_points(paired: pd.DataFrame, later: pd.DataFrame | None, flags: dict[tuple[str, str], str] | None = None) -> pd.DataFrame:
    """One row per (extension dataset, encoder), always 7 x 9 rows: mean clean test mIoU, mean L2 test mIoU (four types)
    and their difference (the mean paired L2 drop) over the seeds with all four types, in points. ``flag`` is the pair
    flag of an N19 pair ('' for a core model), ``block`` the block the runs come from. n_seeds = 0 and NaN while a pair has
    no complete seed."""
    flags = n19_pair_flags() if flags is None else flags
    rows = []
    for ds in N19_DATASETS:
        pts = seed_points(paired, later, ds)
        for model, variant in NINE:
            g = pts[(pts["model"] == model) & (pts["variant"] == variant)]
            n = int(len(g))
            cl, no = (float(g["clean"].mean()), float(g["noisy"].mean())) if n else (float("nan"), float("nan"))
            rows.append(dict(dataset=ds, model=model, variant=variant, block=N19 if model in N19_MODELS else EXT_BLOCK[ds],
                             flag=flags.get((model, ds), ""), n_seeds=n, clean=cl, noisy=no, drop=cl - no))
    return pd.DataFrame(rows, columns=POINT_COLS)


# ------------------------------------------------------------------ rank agreement over nine encoders
RANK_COLS = ["scope", "subset", "dataset", "n", "n_expected", "n_excluded", "n_datasets", "min_seeds", "rho", "rho_lo", "rho_hi",
             "rho_p", "tau", "tau_lo", "tau_hi", "separated", "excluded", "block"]
RANK_DATASETS = (*DATASETS, *N19_DATASETS)   # the nine segmentation datasets in reporting order


def subset_encoders(dataset: str, subset: str, flags: dict[tuple[str, str], str]) -> tuple[tuple[str, str], ...]:
    """Encoders of ``subset`` on ``dataset``: all nine, or ('in_domain') the nine without the pairs flagged out of domain."""
    enc = RV.encoders_of(dataset) if dataset in DATASETS else NINE
    if subset == "all":
        return tuple(enc)
    return tuple((m, v) for m, v in enc if flags.get((m, dataset), "") != OUT_OF_DOMAIN)


SEP_ALPHA = 0.05


def _separated(p: Any) -> bool:
    """Rho is separated from zero: its one-sided permutation p over the encoders is below SEP_ALPHA. The seed bootstrap
    interval is not the criterion: it bounds seed noise for the encoders at hand and can exclude zero with five encoders
    whose ranking no permutation test can tell from chance."""
    return bool(p is not None and np.isfinite(p) and p < SEP_ALPHA)


def rank_nine(paired: pd.DataFrame, later: pd.DataFrame | None, flags: dict[tuple[str, str], str] | None = None,
              n_boot: int = RV.RANK_BOOT, n_perm: int = RV.RANK_PERM, seed: int = RV.RANK_SEED, min_seeds: int = 2) -> pd.DataFrame:
    """Rank agreement with nine encoders on every segmentation dataset. Per dataset and subset ('all': the nine
    encoders, 'in_domain': without the encoders whose pair is flagged out of domain on that dataset) Spearman's rho and
    Kendall's tau-b between the mean clean test mIoU and the mean L2 test mIoU over the encoders, with the 2.5 and 97.5
    percentiles of a bootstrap over seeds within each encoder and the one-sided permutation p of rho, as
    robustness.rank_agreement defines them. A dataset counts for a subset when every encoder of the subset has
    ``min_seeds`` seeds with all four types, else its row has n = 0. Both subsets of a dataset use the same bootstrap
    draws, and each dataset has its own generator (``seed`` and the dataset's position), so a dataset's values do not
    depend on which other datasets have run. ``separated``: the permutation p of rho is below SEP_ALPHA (never set on a
    pooled row). Pooled rows (scope
    'pooled', one per subset): the mean of the per-dataset values over the datasets that count, each dataset once,
    with the interval of the same bootstrap draws. The core datasets enter with their nine encoders of A1 and S3 to S6
    (the points of robustness.rank_agreement, so rho and tau equal the existing values)."""
    flags = n19_pair_flags() if flags is None else flags
    rows: list[dict[str, Any]] = []
    boots: dict[tuple[str, str], np.ndarray] = {}
    for k, ds in enumerate(RANK_DATASETS):
        block = "A1" if ds in DATASETS else f"{EXT_BLOCK[ds]},{N19}"
        pts = seed_points(paired, later, ds)
        order = [e for e in subset_encoders(ds, "all", flags)]
        ns = {e: int(((pts["model"] == e[0]) & (pts["variant"] == e[1])).sum()) for e in order}
        present = [e for e in order if ns[e] >= min_seeds]
        rng = np.random.default_rng([seed, k])
        bc = bn = None
        if present:   # one set of draws per dataset, columns in the order of ``present``
            pp = pd.concat([pts[(pts["model"] == m) & (pts["variant"] == v)] for m, v in present], ignore_index=True)
            bc, bn = RV._boot_means(pp, rng, n_boot)
            mean = pp.groupby(["model", "variant"], sort=False)[["clean", "noisy"]].mean()
        done: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
        for subset in SUBSETS:
            enc = subset_encoders(ds, subset, flags)
            excl = [m for m, _v in order if (m, _v) not in enc]
            base = dict(scope="dataset", subset=subset, dataset=ds, n_expected=len(enc), n_excluded=len(excl),
                        excluded=",".join(excl), block=block)
            if not enc or any(e not in present for e in enc):
                rows.append(dict(base, n=0, n_datasets=0, min_seeds=min((ns[e] for e in enc), default=0), separated=False))
                continue
            if enc in done:   # the subset removes nothing: the same values, no second pass
                rows.append(dict(done[enc], **base))
                boots[(ds, subset)] = boots[(ds, SUBSETS[0])]
                continue
            idx = [present.index(e) for e in enc]
            cl, no = mean["clean"].to_numpy()[idx], mean["noisy"].to_numpy()[idx]
            rho, tau, _slope, _pear = RV._rank_stats(cl, no)
            b = np.array([RV._rank_stats(x[idx], y[idx])[:2] for x, y in zip(bc, bn)])
            boots[(ds, subset)] = b
            lo, hi = np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
            pv = RV._perm_p(cl, no, rng, n_perm) if np.isfinite(rho) else float("nan")
            r = dict(n=len(enc), n_datasets=1, min_seeds=min(ns[e] for e in enc), rho=rho, rho_lo=lo[0], rho_hi=hi[0],
                     rho_p=pv, tau=tau, tau_lo=lo[1], tau_hi=hi[1], separated=_separated(pv))
            done[enc] = r
            rows.append(dict(r, **base))
    for subset in SUBSETS:
        mem = [r for r in rows if r["scope"] == "dataset" and r["subset"] == subset and r["n"]]
        if not mem:
            rows.append(dict(scope="pooled", subset=subset, dataset="all", n=0, n_expected=0, n_excluded=0, n_datasets=0,
                             min_seeds=0, separated=False, excluded="", block=""))
            continue
        b = np.nanmean(np.stack([boots[(r["dataset"], subset)] for r in mem]), axis=0)
        lo, hi = np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
        rows.append(dict(scope="pooled", subset=subset, dataset="all", n=int(sum(r["n"] for r in mem)),
                         n_expected=int(sum(r["n_expected"] for r in mem)), n_excluded=int(sum(r["n_excluded"] for r in mem)),
                         n_datasets=len(mem), min_seeds=int(min(r["min_seeds"] for r in mem)),
                         rho=float(np.nanmean([r["rho"] for r in mem])), rho_lo=lo[0], rho_hi=hi[0],
                         tau=float(np.nanmean([r["tau"] for r in mem])), tau_lo=lo[1], tau_hi=hi[1],
                         separated=False, excluded="", block=",".join(r["dataset"] for r in mem)))
    return pd.DataFrame(rows).reindex(columns=RANK_COLS)


# ------------------------------------------------------------------ extension-encoder contrasts per extension dataset
CONTRAST_COLS = [*ST.CONTRAST_COLS, "flag"]


def n19_contrasts(paired: pd.DataFrame, later: pd.DataFrame | None, flags: dict[tuple[str, str], str] | None = None,
                  margin: float = 3.0, planned: int = PLANNED_SEEDS) -> pd.DataFrame:
    """Per extension dataset and contrast of CONTRASTS: d = mean L2 drop over the four types of the extension encoder
    (N19) minus that of its reference core model (D block, main arm), per seed that has all eight runs
    (stats._contrast_row: paired t with the 95 % interval, TOST at ``margin`` with the 90 % interval, MDE). ``contrast``
    is the row key, mean_a the extension encoder's mean drop, mean_b the reference's, ``flag`` the pair flag of the
    extension encoder on the dataset. n = 0 while the pair has no complete seed."""
    flags = n19_pair_flags() if flags is None else flags
    rev = n19_rows(later)
    rows = []
    for ds in N19_DATASETS:
        for stem, a, b in CONTRASTS:
            xa = ST.type_avg_drop(rev, a, ds, variant=N19_VARIANT[a]) if len(rev) else pd.Series(dtype=float)
            xb = ST._planned(ST.type_avg_drop(paired, b, ds), planned)
            r = ST._contrast_row(xa, xb, margin, dataset=ds, contrast=stem, model=f"{a}-{b}", quantity="drop")
            r.update(note=f"{N19} - {EXT_BLOCK[ds]}" + (f", {r['note']}" if r["note"] else ""), flag=flags.get((a, ds), ""))
            rows.append(r)
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


# ------------------------------------------------------------------ all tables
TABLE_FILES = {"n19_points": "stats_n19_points", "rank_nine": "stats_rank_nine", "n19_contrasts": "stats_n19_contrasts"}


def run_all(paired: pd.DataFrame, later: pd.DataFrame | None, flags: dict[tuple[str, str], str] | None = None) -> dict[str, pd.DataFrame]:
    """The three tables from the main paired runs (paired.csv) and the later-block paired runs (paired_later.csv)."""
    flags = n19_pair_flags() if flags is None else flags
    return {"n19_points": encoder_points(paired, later, flags), "rank_nine": rank_nine(paired, later, flags),
            "n19_contrasts": n19_contrasts(paired, later, flags)}
