"""Pairing of every block and arm of configs/grid.yaml (analysis.aggregate.paired_table).

Each noisy run pairs with the clean run of the same model, dataset and seed whose training setup is its own: the same
learning rate (a matched-rate arm pairs within its rate, never with the clean run of the other rate), the same decoder
head, loss and training subset. Only the noisy-side treatments keep the main clean run: N2's own noisy learning rates
(SAT x3, LVD x1/9; the N2 runs N6 and N8 reuse pair within their rate), A5's clean validation labels, N3's fixed-length
training. Every cell (model, dataset, condition, level, variant) has one baseline setup.

The small tables below are built from job dicts the way the fleet writes them (``overrides`` as in grid.py) and go
through ``job_rows`` and ``variant_key`` with ``main_lr_mults``, so they pin the whole path a finished run takes. The
last test enumerates the full grid with src/geocv/grid.py and checks the invariant for every job.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import aggregate as A  # noqa: E402
from analysis.constants import EXT_DATASETS, MATCHED_ARMS, REALCOV_VARIANT  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {"frozen_encoder": False, "train_subset": None, "val_labels": "noisy", "lr_mult": 1.0, "bands": None,
            "max_epochs": 50, "class_weighted": False, "init": "pretrained", "early_stopping": True, "keep_checkpoint": False}
# overrides that do not change the clean model (the noisy-side treatments) and the kept checkpoint
NOISY_SIDE = {"keep_checkpoint", "val_labels", "early_stopping", "max_epochs"}


def job(block: str, model: str, ds: str, cond: str, level: str, seed: int, **ov) -> dict:
    o = dict(DEFAULTS, **ov)
    tag = "-".join(f"{k}{v}" for k, v in sorted(ov.items()))
    return {"job_id": f"{block}-{model}-{ds}-{cond}-{level}-s{seed}-{tag}".lower(), "block": block, "model": model,
            "dataset": ds, "condition": cond, "level": level, "seed": seed, "noise_seed": seed, "overrides": o}


@pytest.fixture()
def decisions(tmp_path: Path) -> Path:
    """results/decisions with the applied DINOv3-LVD pick (x1/3 on both core datasets), as on the fleet."""
    d = tmp_path / "decisions"
    d.mkdir()
    (d / "lr_dinov3_lvd.json").write_text(json.dumps(
        {ds: {"applied": True, "model": "dinov3_lvd", "pick": "1/3"} for ds in ("burn_scars", "flair2")}))
    return d


def pair(jobs: list[dict], decisions: Path | None) -> pd.DataFrame:
    runs = A.job_rows(jobs, A.main_lr_mults(decisions))
    runs["test_miou"] = 0.8 - 0.01 * np.arange(len(runs)) / len(runs)
    p, warns = A.paired_table(runs)
    assert not warns, warns
    return p.set_index(p["job_id"])


def clean_of(p: pd.DataFrame, j: dict) -> str:
    return p.set_index("run_id").loc[p.loc[j["job_id"], "clean_run_id"], "job_id"]


# ------------------------------------------------------------------ (1) the main learning rate per (model, dataset)

def test_main_rate_comes_from_the_grid_and_the_decisions(tmp_path, decisions):
    grid = A.grid_main_lr_mults()
    for _b, ds, *_ in EXT_DATASETS:   # d_regrid_lr: LVD at x1/3 on every D-block dataset, every other model x1
        assert grid[("dinov3_lvd", ds)] == 0.3333 and ("dinov3_sat", ds) not in grid
    assert grid[("dinov3_lvd", "burn_scars")] == grid[("dinov3_lvd", "flair2")] == 0.3333   # n7_regrid_lr
    # without a decisions directory the core datasets keep every model at x1 (synthetic trees); the D datasets do not move
    none = A.main_lr_mults(None)
    assert ("dinov3_lvd", "burn_scars") not in none and none[("dinov3_lvd", "kuro_siwo")] == 0.3333
    # the decision files are authoritative on the datasets they decide; the grid fills the rest
    other = tmp_path / "other"
    other.mkdir()
    (other / "lr_dinov3_lvd.json").write_text(json.dumps({"flair2": {"applied": True, "model": "dinov3_lvd", "pick": "1"}}))
    (other / "lr_resnet50_a6.json").write_text(json.dumps({"burn_scars": {"applied": True, "model": "resnet50", "pick": "3"}}))
    lr = A.main_lr_mults(other)
    assert lr[("dinov3_lvd", "flair2")] == 1.0 and lr[("dinov3_lvd", "burn_scars")] == 0.3333
    assert ("resnet50", "burn_scars") not in lr   # an A6 pick is the ablation's own rate
    assert A.main_lr_mults(decisions)[("dinov3_lvd", "chesapeake")] == 0.3333


def test_grid_rates_must_agree_between_blocks():
    cfg = {"datasets": {"core": ["burn_scars"]},
           "blocks": {"n7_regrid_lr": {"dinov3_lvd": "1/3"}, "n14_regrid_lr": {"dinov3_lvd": "1"}}}
    with pytest.raises(ValueError, match="n14_regrid_lr"):
        A.grid_main_lr_mults(cfg)


def test_d_block_lvd_main_arm_is_the_x13_rate(decisions):
    """D1 sub-blocks for DINOv3-LVD: core and REAL at x1/3 (the main arm, variant ''), mlr at x1 (its own arm), dec at x1/3
    with a second head. Before the change the x1/3 runs were 'lr_mult=0.3333' and paired with the x1 clean run, and the
    decoder runs ('decoder=X;lr_mult=0.3333') found no clean run at all."""
    ds, third = "chesapeake", 0.3333
    js = {}
    for s in (1, 2):
        js[("core", "clean", s)] = job("D1", "dinov3_lvd", ds, "clean", "clean", s, lr_mult=third)
        js[("core", "shift", s)] = job("D1", "dinov3_lvd", ds, "shift", "L2", s, lr_mult=third)
        js[("real", "nlcd", s)] = job("D1", "dinov3_lvd", ds, "nlcd", "REAL", s, lr_mult=third)
        js[("mlr", "clean", s)] = job("D1", "dinov3_lvd", ds, "clean", "clean", s, lr_mult=1.0)
        js[("mlr", "shift", s)] = job("D1", "dinov3_lvd", ds, "shift", "L2", s, lr_mult=1.0)
        js[("dec", "clean", s)] = job("D1", "dinov3_lvd", ds, "clean", "clean", s, lr_mult=third, decoder="sam_lite")
        js[("dec", "shift", s)] = job("D1", "dinov3_lvd", ds, "shift", "L2", s, lr_mult=third, decoder="sam_lite")
    p = pair(list(js.values()), decisions)
    for s in (1, 2):
        for sub, cond, base in (("core", "shift", "core"), ("real", "nlcd", "core"), ("mlr", "shift", "mlr"),
                                ("dec", "shift", "dec")):
            r = p.loc[js[(sub, cond, s)]["job_id"]]
            assert clean_of(p, js[(sub, cond, s)]) == js[(base, "clean", s)]["job_id"], (sub, s)
            assert r.variant == {"core": "", "real": "", "mlr": "lr_mult=1", "dec": "decoder=sam_lite"}[sub]
            assert r.arm == ("D1 matched lr" if sub == "mlr" else "")
    # the same job without a decisions directory: the D rate is the grid's, never a decision
    assert pair([js[("core", "clean", 1)], js[("core", "shift", 1)]], None).loc[js[("core", "shift", 1)]["job_id"], "variant"] == ""


def test_d_block_sat_mlr_arm_pairs_within_its_rate(decisions):
    ds = "dfc2020"
    js = [job("D3", "dinov3_sat", ds, c, lv, 1, lr_mult=m) for m in (1.0, 0.3333) for c, lv in (("clean", "clean"), ("coarse", "L2"))]
    p = pair(js, decisions)
    x1, x13 = js[1], js[3]
    assert clean_of(p, x1) == js[0]["job_id"] and p.loc[x1["job_id"]].arm == ""
    assert clean_of(p, x13) == js[2]["job_id"] and p.loc[x13["job_id"]].arm == "D3 matched lr"
    assert p.loc[x13["job_id"]].baseline_variant == "lr_mult=0.3333"


def test_realcov_real_arm_pairs_with_its_own_coverage_baseline(decisions):
    """Kuro Siwo (D6): the CEMS REAL arm trains on the covered tiles (train_subset realcov) and pairs with the realcov clean
    run of its seed, not with the full-subset clean run; LVD at its x1/3 main rate on both."""
    ds = "kuro_siwo"
    js = []
    for m, lr in (("dinov3_sat", 1.0), ("dinov3_lvd", 0.3333)):
        js += [job("D6", m, ds, "clean", "clean", 1, lr_mult=lr),
               job("D6", m, ds, "clean", "clean", 1, lr_mult=lr, train_subset="realcov"),
               job("D6", m, ds, "cems", "REAL", 1, lr_mult=lr, train_subset="realcov"),
               job("D6", m, ds, "shift", "L2", 1, lr_mult=lr)]
    p = pair(js, decisions)
    for k in (0, 4):
        full, cov, real, synth = js[k:k + 4]
        assert p.loc[real["job_id"]].variant == p.loc[real["job_id"]].baseline_variant == REALCOV_VARIANT
        assert clean_of(p, real) == cov["job_id"] and clean_of(p, synth) == full["job_id"]


# ------------------------------------------------------------------ (2) matched-rate arms

def test_n12_matched_arm_reuses_the_clean_runs_of_its_rate(decisions):
    """N12 has no clean cell: SAT x1/3 at LR pairs with the N1 (seed 1) / N6 (seed 2) x1/3 clean run, LVD x1 at LR with
    the A1 x1 pick arm (seed 1) / N8 (seed 2) x1 clean run, the main-rate N12 runs with the A1 clean run."""
    burn = "burn_scars"
    clean = {("sat", 1, "main"): job("A1", "dinov3_sat", burn, "clean", "clean", 1),
             ("sat", 2, "main"): job("A1", "dinov3_sat", burn, "clean", "clean", 2),
             ("sat", 1, "arm"): job("N1", "dinov3_sat", burn, "clean", "clean", 1, lr_mult=0.3333),
             ("sat", 2, "arm"): job("N6", "dinov3_sat", burn, "clean", "clean", 2, lr_mult=0.3333),
             ("lvd", 1, "main"): job("A2", "dinov3_lvd", burn, "clean", "clean", 1, lr_mult=0.3333),
             ("lvd", 2, "main"): job("A1", "dinov3_lvd", burn, "clean", "clean", 2, lr_mult=0.3333),
             ("lvd", 1, "arm"): job("A1", "dinov3_lvd", burn, "clean", "clean", 1, lr_mult=1.0),
             ("lvd", 2, "arm"): job("N8", "dinov3_lvd", burn, "clean", "clean", 2, lr_mult=1.0)}
    noisy = {("sat", s, k): job("N12", "dinov3_sat", burn, "omission", "LR", s, lr_mult=0.3333 if k == "arm" else 1.0)
             for s in (1, 2) for k in ("main", "arm")}
    noisy |= {("lvd", s, k): job("N12", "dinov3_lvd", burn, "omission", "LR", s, lr_mult=1.0 if k == "arm" else 0.3333)
              for s in (1, 2) for k in ("main", "arm")}
    p = pair([*clean.values(), *noisy.values()], decisions)
    for key, j in noisy.items():
        assert clean_of(p, j) == clean[key]["job_id"], key
        assert p.loc[j["job_id"]].arm == ("N12 matched lr" if key[2] == "arm" else "")


@pytest.mark.parametrize("impl,block", [("mask2former_full", "N11"), ("sam_pretrained", "N15"), ("segformer_mlp", "N7")])
def test_decoder_blocks_matched_arm_pairs_within_head_and_rate(decisions, impl, block):
    ds = "flair2"
    rates = {"dinov3_sat": (1.0, 0.3333), "dinov3_lvd": (0.3333, 1.0)}   # (main, matched)
    js = {}
    for m, (main, other) in rates.items():
        for k, lr in (("main", main), ("arm", other)):
            for c, lv in (("clean", "clean"), ("boundary", "L2")):
                js[(m, k, c)] = job(block, m, ds, c, lv, 3, lr_mult=lr, decoder=impl)
    js[("unet", "main", "clean")] = job("A1", "dinov3_sat", ds, "clean", "clean", 3)
    p = pair(list(js.values()), decisions)
    for m in rates:
        for k in ("main", "arm"):
            r = p.loc[js[(m, k, "boundary")]["job_id"]]
            assert clean_of(p, js[(m, k, "boundary")]) == js[(m, k, "clean")]["job_id"], (m, k)
            assert r.arm == (f"{block} matched lr" if k == "arm" else "")
            assert r.baseline_variant == r.variant and r.variant.startswith(f"decoder={impl}")


def test_n14_loss_arms_pair_with_their_own_clean_run(decisions):
    ds = "burn_scars"
    js = []
    for m, lr in (("dinov3_lvd", 0.3333), ("resnet50", 1.0)):
        js += [job("A1", m, ds, "clean", "clean", 4, lr_mult=lr), job("A1", m, ds, "shift", "L2", 4, lr_mult=lr)]
        for loss in ("gce", "bootstrap"):
            js += [job("N14", m, ds, "clean", "clean", 4, lr_mult=lr, loss=loss), job("N14", m, ds, "shift", "L2", 4, lr_mult=lr, loss=loss)]
    p = pair(js, decisions)
    for k in range(0, len(js), 2):
        assert clean_of(p, js[k + 1]) == js[k]["job_id"]
        loss = js[k]["overrides"].get("loss")
        assert p.loc[js[k + 1]["job_id"]].variant == (f"loss={loss}" if loss else "")   # LVD's x1/3 is its main rate


def test_n13_extra_seeds_join_the_main_grid(decisions):
    js = [job(b, "dofa_l", "burn_scars", c, lv, s) for b, s in (("A1", 5), ("N13", 6), ("N13", 8))
          for c, lv in (("clean", "clean"), ("coarse", "L2"))]
    p = pair(js, decisions)
    assert set(p.variant) == {""}
    for k in range(0, len(js), 2):
        assert clean_of(p, js[k + 1]) == js[k]["job_id"]


def test_existing_noisy_side_treatments_keep_the_main_clean_run(decisions):
    """N2's own noisy-lr runs (SAT x3, LVD x1/9), A5 and N3 pair with the main clean run. The N2 runs a matched-rate arm
    reuses pair within their rate: SAT x1/3 in N6, and now LVD x1 (x3 of the x1/3 pick, worst L2 type,
    seeds 1-2) in N8, whose seeds 3-5 of the same cell pair with the x1 clean run (grid.py aliases those N8 cells to the
    N2 runs; earlier, seeds 1-2 paired with the x1/3 main clean run, so the cell mixed two baselines)."""
    burn = "burn_scars"
    js = {"sat": job("A1", "dinov3_sat", burn, "clean", "clean", 1), "lvd": job("A2", "dinov3_lvd", burn, "clean", "clean", 1, lr_mult=0.3333),
          "lvd_x1": job("A1", "dinov3_lvd", burn, "clean", "clean", 1, lr_mult=1.0),
          "lvd_s2": job("A1", "dinov3_lvd", burn, "clean", "clean", 2, lr_mult=0.3333),
          "lvd_x1_s2": job("N8", "dinov3_lvd", burn, "clean", "clean", 2, lr_mult=1.0),
          "lvd_s3": job("A1", "dinov3_lvd", burn, "clean", "clean", 3, lr_mult=0.3333),
          "lvd_x1_s3": job("N8", "dinov3_lvd", burn, "clean", "clean", 3, lr_mult=1.0),
          "sat13": job("N1", "dinov3_sat", burn, "clean", "clean", 1, lr_mult=0.3333),
          "n2_lvd_x1": job("N2", "dinov3_lvd", burn, "coarse", "L2", 1, lr_mult=1.0),
          "n2_lvd_x1_s2": job("N2", "dinov3_lvd", burn, "coarse", "L2", 2, lr_mult=1.0),
          "n8_lvd_x1_s3": job("N8", "dinov3_lvd", burn, "coarse", "L2", 3, lr_mult=1.0),
          "n2_lvd_x19": job("N2", "dinov3_lvd", burn, "coarse", "L2", 1, lr_mult=0.1111),
          "n2_sat_x3": job("N2", "dinov3_sat", burn, "coarse", "L2", 1, lr_mult=3.0),
          "n2_sat_x13": job("N2", "dinov3_sat", burn, "coarse", "L2", 1, lr_mult=0.3333),
          "a5": job("A5", "dinov3_sat", burn, "coarse", "L2", 1, val_labels="clean"),
          "n3": job("N3", "dinov3_sat", burn, "coarse", "L2", 1, early_stopping=False),
          "n8_lvd_x1": job("N8", "dinov3_lvd", burn, "shift", "L2", 1, lr_mult=1.0)}
    p = pair(list(js.values()), decisions)
    want = {"n2_lvd_x1": "lvd_x1", "n2_lvd_x1_s2": "lvd_x1_s2", "n8_lvd_x1_s3": "lvd_x1_s3", "n2_lvd_x19": "lvd",
            "n2_sat_x3": "sat", "n2_sat_x13": "sat13", "a5": "sat", "n3": "sat", "n8_lvd_x1": "lvd_x1"}
    for k, base in want.items():
        assert clean_of(p, js[k]) == js[base]["job_id"], k
    assert p.loc[js["n2_sat_x13"]["job_id"]].arm == "N6 matched lr"
    for k in ("n2_lvd_x1", "n2_lvd_x1_s2", "n8_lvd_x1_s3"):   # one cell (LVD, burn, coarse L2, 'lr_mult=1'), one baseline
        r = p.loc[js[k]["job_id"]]
        assert (r.variant, r.baseline_variant, r.arm) == ("lr_mult=1", "lr_mult=1", "N8 matched lr"), k
    for k in ("n2_lvd_x19", "n2_sat_x3"):
        assert p.loc[js[k]["job_id"]].arm == "" and p.loc[js[k]["job_id"]].baseline_variant == "", k


def test_matched_arms_cover_every_matched_block_of_the_grid():
    """constants.MATCHED_ARMS against configs/grid.yaml: one arm per (block, model) of n7_matched (every decoder block),
    n8_rates, n12_matched and d_matched (every D block), and constants.EXT_DATASETS = blocks.d_blocks / d_real."""
    import yaml

    from analysis.constants import DECODERS, D_DECODER_MODELS, D_DECODERS, D_REALCOV
    b = yaml.safe_load((REPO / "configs" / "grid.yaml").read_text())["blocks"]
    have = {(a["block"], a["model"]) for a in MATCHED_ARMS}
    dec_blocks = {blk for _i, blk, _s, _l in DECODERS}
    assert {b[f"{blk.lower()}_decoder"] for blk in dec_blocks} == {impl for impl, *_ in DECODERS}
    want = {(blk, m) for blk in dec_blocks for m in b["n7_matched"]} | {("N8", m) for m in b["n8_rates"]}
    want |= {("N12", m) for m in b["n12_matched"]} | {(blk, m) for blk in b["d_blocks"] for m in b["d_matched"]}
    assert want <= have, sorted(want - have)
    assert {blk: ds for blk, ds, *_ in EXT_DATASETS} == b["d_blocks"]
    assert {ds: real for _b, ds, _t, _l, real in EXT_DATASETS if real} == b["d_real"]
    assert tuple(b["d_realcov"]) == D_REALCOV and tuple(b["d_decoders"]) == D_DECODERS
    assert tuple(b["d_decoder_models"]) == D_DECODER_MODELS


# ------------------------------------------------------------------ the full grid

def test_every_grid_job_pairs_with_a_clean_run_of_its_own_training_setup(decisions):
    """Every job of the live grid (src/geocv/grid.py on configs/grid.yaml, the fleet's worst-type and lr resolutions)
    as a run row: no noisy job lacks a clean baseline, each pairs with a clean run whose training overrides equal its
    own apart from the noisy-side treatments (N2's own learning rates, A5's validation labels, N3's stopping rule), and
    every cell pairs all its runs with clean runs of one training setup. The last check is the one that sees an N2 run
    sitting in a rate arm's cell at another rate (the N2 learning-rate exemption alone cannot)."""
    G = pytest.importorskip("geocv.grid")
    res_path = REPO / "fleet" / "queues" / "grid.jsonl.resolutions.json"
    r0 = G.Resolutions.load(res_path) if res_path.exists() else G.Resolutions()
    if not r0.worst:
        pytest.skip("no worst-type resolutions (fleet/queues/grid.jsonl.resolutions.json)")
    jobs = G.Grid(G.load_config(), G.Resolutions(worst=r0.worst, lr_picks=r0.lr_picks)).build()
    runs = A.job_rows(jobs, A.main_lr_mults(decisions))
    p, warns = A.paired_table(runs)
    assert not warns, warns[:5]
    ov = dict(zip(p.run_id, p.overrides.map(json.loads)))
    noisy = p[p.condition != "clean"]
    assert noisy.clean_run_id.astype(bool).all()
    bad = []
    for r in noisy.itertuples():
        a = {k: v for k, v in ov[r.run_id].items() if k not in NOISY_SIDE}
        c = {k: v for k, v in ov[r.clean_run_id].items() if k not in NOISY_SIDE}
        if r.block == "N2" and not r.arm:   # N2's own noisy-lr runs only; the ones N6 / N8 reuse are held to their rate
            a.pop("lr_mult")
            c.pop("lr_mult")
        if a != c:
            bad.append((r.job_id, r.variant, r.baseline_variant))
    assert not bad, bad[:10]
    setup = noisy.clean_run_id.map(lambda c: json.dumps({k: v for k, v in ov[c].items() if k not in NOISY_SIDE}, sort_keys=True))
    per_cell = setup.groupby([noisy[k] for k in ("model", "dataset", "condition", "level", "variant")]).nunique()
    assert (per_cell == 1).all(), per_cell[per_cell > 1].index.tolist()[:10]
    n2_lvd_x1 = noisy[(noisy.block == "N2") & (noisy.model == "dinov3_lvd") & (noisy.variant == "lr_mult=1")]
    assert len(n2_lvd_x1) == 4 and (n2_lvd_x1.arm == "N8 matched lr").all()   # 2 datasets x worst type x seeds 1-2
    arms = noisy[noisy.arm != ""]
    assert (arms.baseline_variant == arms.variant).all()
    for blk in ("N7", "N9", "N10", "N11", "N15"):
        assert (arms.block == blk).sum() == 80, blk   # 2 models x 2 datasets x 4 L2 types x 5 seeds
    assert (arms.block == "N12").sum() == 80 and all((arms.block == blk).sum() == 40 for blk, *_ in EXT_DATASETS)


# ------------------------------------------------------------------ the audit CLI

def test_pairing_audit_counts_finished_runs_and_queued_jobs(tmp_path, decisions):
    """analysis.pairing_audit on a two-run tree and a DB whose queued jobs complete the D6 arms: the finished LVD x1/3
    noisy run waits for its queued clean run, the queued REAL job pairs with the queued realcov clean job."""
    import sqlite3

    from analysis import pairing_audit as PA

    res = tmp_path / "ours"
    finished = [job("D6", "dinov3_lvd", "kuro_siwo", "shift", "L2", 1, lr_mult=0.3333),
                job("D6", "dinov3_sat", "kuro_siwo", "clean", "clean", 1)]
    queued = [job("D6", "dinov3_lvd", "kuro_siwo", "clean", "clean", 1, lr_mult=0.3333),
              job("D6", "dinov3_lvd", "kuro_siwo", "clean", "clean", 1, lr_mult=0.3333, train_subset="realcov"),
              job("D6", "dinov3_lvd", "kuro_siwo", "cems", "REAL", 1, lr_mult=0.3333, train_subset="realcov"),
              job("D6", "dinov3_lvd", "kuro_siwo", "clean", "clean", 1, lr_mult=1.0),
              job("D6", "dinov3_lvd", "kuro_siwo", "shift", "L2", 1, lr_mult=1.0)]
    for k, j in enumerate(finished):
        d = res / f"run{k}"
        d.mkdir(parents=True)
        (d / "job.json").write_text(json.dumps(j))
        (d / "metrics.json").write_text(json.dumps({"test_miou": 0.7}))
        (d / "DONE").touch()
    db = tmp_path / "fleet.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE jobs (job_id TEXT, run_id TEXT, block TEXT, model TEXT, dataset TEXT, condition TEXT, level TEXT, "
                "seed INT, noise_seed INT, overrides TEXT, lane TEXT, priority INT, mask_sha TEXT, subset_sha TEXT, attempt INT, "
                "worker_id TEXT, status TEXT, finished_at TEXT)")
    for k, j in enumerate(finished + queued):
        con.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,'',0,NULL,NULL,0,'',?,'')",
                    (j["job_id"], f"run{k}" if k < 2 else f"q{k}", j["block"], j["model"], j["dataset"], j["condition"],
                     j["level"], j["seed"], j["noise_seed"], json.dumps(j["overrides"]), "done" if k < 2 else "queued"))
    con.commit()
    con.close()
    t, warns = PA.audit(res, db, decisions)
    rows = {(r.arm, r.kind): r for r in t.itertuples()}
    core = rows[("core", "finished")]
    assert (core.n_noisy, core.n_paired, core.n_clean_queued) == (1, 0, 1) and any("no clean baseline" in w for w in warns)
    real = rows[("real", "queued")]
    assert (real.n_noisy, real.n_paired, real.baseline, real.setup_mismatch) == (1, 1, "train_subset=realcov x1", 0)
    mlr = rows[("mlr", "queued")]
    assert (mlr.n_noisy, mlr.n_paired, mlr.baseline) == (1, 1, "lr_mult=1 x1")
    assert rows[("realcov", "queued")].n_clean == 1 and int(t.setup_mismatch.sum()) == 0
    assert int(t.mixed_cells.sum()) == 0 and t.attrs["mixed_cells"] == 0


def test_pairing_audit_flags_a_cell_with_two_baseline_setups():
    """pairing_audit.mixed_cells: one cell whose seed-1 run pairs with an x1/3 clean run and whose seed-3 run with an x1
    clean run (the N2 / N8 LVD x1 cells before the change) is flagged; the same cell paired within its rate is not."""
    from analysis import pairing_audit as PA

    ov = {"c13": dict(DEFAULTS, lr_mult=0.3333), "c1": dict(DEFAULTS, lr_mult=1.0), "c1b": dict(DEFAULTS, lr_mult=1.0)}
    cell = dict(model="dinov3_lvd", dataset="burn_scars", condition="coarse", level="L2", variant="lr_mult=1")
    mixed = pd.DataFrame([dict(cell, run_id="n2s1", seed=1, clean_run_id="c13"), dict(cell, run_id="n8s3", seed=3, clean_run_id="c1")])
    assert PA.mixed_cells(mixed, ov) == {tuple(cell.values())}
    same = mixed.assign(clean_run_id=["c1b", "c1"])
    assert PA.mixed_cells(same, ov) == set()
