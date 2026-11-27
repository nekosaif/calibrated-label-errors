"""analysis/stats.py decoder_contrast (H5, block N7) and matched_rate_all (H6, block N8) on synthetic cells.

A small paired table is built by hand: five models x two datasets x clean + four L2 types x five seeds under the UNet
head (variant ''), the same under the SegFormer head (variant 'decoder=segformer_mlp') with a known constant offset in
the drop, the N7 matched-rate arm, and the N8 arms (LVD x1, the others x1/3) with a known rate effect. The tests check
the contrasts recover the planted effects, that TOST passes exactly where the planted effect is inside the margin, and
that an empty table gives n = 0 rows (the placeholders path) rather than an exception.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from analysis import aggregate as A  # noqa: E402
from analysis import stats as S  # noqa: E402
from analysis.constants import CORE_MODELS, DATASETS, NOISE_TYPES, RATE_VARIANT  # noqa: E402

SEGF = "decoder=segformer_mlp"


def _runs(rng: np.random.Generator, model: str, ds: str, variant: str, block: str, clean: float, drop: float,
          seeds=range(1, 6), types=NOISE_TYPES) -> list[dict]:
    out = []
    for s in seeds:
        c = clean + rng.normal(0, 0.004)
        out.append(dict(run_id=f"{model}-{ds}-{variant}-clean-{s}", block=block, model=model, dataset=ds, condition="clean",
                        level="clean", seed=s, variant=variant, test_miou=c, lane="x"))
        for t in types:
            out.append(dict(run_id=f"{model}-{ds}-{variant}-{t}-{s}", block=block, model=model, dataset=ds, condition=t,
                            level="L2", seed=s, variant=variant, test_miou=c - (drop + rng.normal(0, 0.006)) / 100.0, lane="x"))
    return out


def synthetic(dec_offset: float = 1.0, rate_effect: float = -2.0, with_blocks: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[dict] = []
    base = {"dinov3_sat": 18.0, "dinov3_lvd": 14.0, "dofa_l": 17.0, "terramind_l": 13.0, "resnet50": 16.0}
    for ds in DATASETS:
        for m in CORE_MODELS:
            rows += _runs(rng, m, ds, "", "A1", 0.8, base[m])
            if with_blocks:
                rows += _runs(rng, m, ds, SEGF, "N7", 0.79, base[m] + dec_offset)
                other = RATE_VARIANT["Third"][m] or RATE_VARIANT["One"][m]   # the rate the model does not have in A1
                block = "N6" if m == "dinov3_sat" else "N8"
                rows += _runs(rng, m, ds, other, block, 0.8, base[m] + rate_effect)
        if with_blocks:
            rows += _runs(rng, "dinov3_sat", ds, f"{SEGF};lr_mult=0.3333", "N7", 0.79, base["dinov3_sat"] + dec_offset + rate_effect)
            rows += _runs(rng, "dinov3_lvd", ds, f"{SEGF};lr_mult=1", "N7", 0.79, base["dinov3_lvd"] + dec_offset - rate_effect)
    runs = pd.DataFrame(rows)
    for k in ("boundary_miou_d", "val_miou_clean_at_best", "mem_rate_at_best", "stop_epoch", "best_epoch"):
        runs[k] = np.nan
    runs["analysis"] = True
    paired, warns = A.paired_table(runs)
    assert not warns, warns
    return paired


def test_matched_arms_pair_with_their_own_clean_run():
    p = synthetic()
    n8 = p[(p.block == "N8") & (p.condition != "clean")]
    assert (n8["arm"] == "N8 matched lr").all() and (n8["baseline_variant"] == n8["variant"]).all()
    n7m = p[(p.block == "N7") & (p.variant.str.contains("lr_mult")) & (p.condition != "clean")]
    assert (n7m["arm"] == "N7 matched lr").all() and (n7m["baseline_variant"] == n7m["variant"]).all()
    n7 = p[(p.block == "N7") & (p.variant == SEGF) & (p.condition != "clean")]
    assert (n7["arm"] == "").all() and (n7["baseline_variant"] == SEGF).all()   # own head, main rate
    a1 = p[(p.block == "A1") & (p.condition != "clean")]
    assert (a1["baseline_variant"] == "").all()


def test_decoder_contrast_recovers_planted_offset():
    p = synthetic(dec_offset=1.0)
    d = S.decoder_contrast(p, tost_margin=3.0)
    for ds in DATASETS:
        r = d[(d.dataset == ds) & (d.contrast == "H5 decoder")].iloc[0]
        assert r.n == 25 and abs(r.est - 1.0) < 0.3 and r.ci_lo < 1.0 < r.ci_hi
        assert bool(r.tost_equivalent) and r.tost_ci_lo > -3.0 and r.tost_ci_hi < 3.0
        assert np.isfinite(r.p_holm) and np.isfinite(r.mde_pts)
        for m in CORE_MODELS:
            rm = d[(d.dataset == ds) & (d.contrast == f"H5 decoder {m}")].iloc[0]
            assert rm.n == 5 and abs(rm.est - 1.0) < 0.5
        n6 = d[(d.dataset == ds) & (d.contrast == "N6 under SegFormer")].iloc[0]
        assert n6.n == 5 and abs(n6.est - ((18 + 1 - 2) - (14 + 1))) < 0.5     # SAT x1/3 segf minus LVD segf
        f1 = d[(d.dataset == ds) & (d.contrast == "F1 under SegFormer")].iloc[0]
        assert f1.n == 5 and abs(f1.est - 4.0) < 0.5
        f2 = d[(d.dataset == ds) & (d.contrast == "F2 under SegFormer")].iloc[0]
        assert f2.n == 5 and abs(f2.est - (15.0 - 16.0)) < 0.5
        ranks = d[(d.dataset == ds) & d.contrast.str.startswith("type ranking SegFormer")]
        assert sorted(ranks.mean_a.tolist()) == [1.0, 2.0, 3.0, 4.0]
        heads = {c: d[(d.dataset == ds) & (d.contrast == c)].iloc[0].est for c in ("mean drop UNet", "mean drop SegFormer", "clean UNet", "clean SegFormer")}
        assert abs(heads["mean drop SegFormer"] - heads["mean drop UNet"] - 1.0) < 0.3
        assert 78.0 < heads["clean SegFormer"] < 80.0 < heads["clean UNet"] < 81.0


def test_decoder_contrast_tost_fails_outside_margin():
    d = S.decoder_contrast(synthetic(dec_offset=6.0), tost_margin=3.0)
    r = d[d.contrast == "H5 decoder"]
    assert (r.n == 25).all() and not r.tost_equivalent.any() and (r.ci_lo > 3.0).all()


def test_matched_rate_all_recovers_rate_effect():
    p = synthetic(rate_effect=-2.0)
    m = S.matched_rate_all(p, tost_margin=3.0)
    for ds in DATASETS:
        for model in CORE_MODELS:
            r = m[(m.dataset == ds) & (m.contrast == f"rate diff {model}")].iloc[0]
            # x1/3 - x1: LVD has x1/3 as its main arm, so its planted effect sits on the x1 arm with the opposite sign
            want = 2.0 if model == "dinov3_lvd" else -2.0
            assert r.n == 5 and abs(r.est - want) < 0.5, (model, r.est)
            best = m[(m.dataset == ds) & (m.contrast == f"best rate {model}")].iloc[0]
            assert best.quantity == ("One" if model == "dinov3_lvd" else "Third")
            for rate in ("One", "Third"):
                arm = m[(m.dataset == ds) & (m.contrast == "arm") & (m.model == model) & (m.quantity == rate)].iloc[0]
                assert arm.n == 5 and 70 < arm.mean_a < 85 and 60 < arm.mean_b < 100
        f2 = m[(m.dataset == ds) & (m.contrast == "F2 at x1/3")].iloc[0]
        assert f2.n == 5 and abs(f2.est - (15.0 - 16.0)) < 0.5 and bool(f2.tost_equivalent) and np.isfinite(f2.p_holm)
        f2one = m[(m.dataset == ds) & (m.contrast == "F2 at x1")].iloc[0]
        assert f2one.n == 5 and abs(f2one.est - (15.0 - 16.0)) < 0.5
        rq1 = m[(m.dataset == ds) & (m.contrast == "RQ1 at x1")].iloc[0]
        assert rq1.n == 5 and abs(rq1.est - (18.0 - 12.0)) < 0.5 and not bool(rq1.tost_equivalent)
        rq13 = m[(m.dataset == ds) & (m.contrast == "RQ1 at x1/3")].iloc[0]
        assert rq13.n == 5 and abs(rq13.est - (16.0 - 14.0)) < 0.5


def test_absent_blocks_give_placeholder_rows():
    p = synthetic(with_blocks=False)
    d = S.decoder_contrast(p)
    unet = d.contrast.isin(["mean drop UNet", "clean UNet"])   # the UNet descriptive rows exist without N7
    assert (d[~unet].n == 0).all() and d[~unet].est.isna().all() and not d.tost_equivalent.fillna(False).astype(bool).any()
    assert (d[unet].n > 0).all()
    m = S.matched_rate_all(p)
    assert m[m.contrast == "F2 at x1/3"].n.eq(0).all() and m[m.contrast == "RQ1 at x1"].n.eq(0).all()
    assert m[(m.contrast == "arm") & (m.quantity == "One") & (m.model != "dinov3_lvd")].n.eq(5).all()
    assert m[m.contrast.str.startswith("best rate")].note.eq("no runs yet").all()
    # decoder_contrast carries the head's impl in an extra 'decoder' column since N9 / N10 (one row
    # set per head, documented in its docstring); this test predates it
    assert list(d.columns) == S.CONTRAST_COLS + ["decoder"] and list(m.columns) == S.CONTRAST_COLS


def test_rate_arm_repairs_within_variant():
    p = synthetic()
    arm = S.rate_arm(p, "dinov3_lvd", "burn_scars", "lr_mult=1")
    assert list(arm.index) == [1, 2, 3, 4, 5] and abs(arm["drop"].mean() - 12.0) < 0.5
    assert S.rate_arm(p, "dinov3_lvd", "burn_scars", "lr_mult=3").empty
