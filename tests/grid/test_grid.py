"""Tests for the RUN-GRID generator (src/geocv/grid.py). Pure Python + pyyaml; no torch needed."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from geocv import grid as G  # noqa: E402

CFG = G.load_config(REPO / "configs" / "grid.yaml")
PLACEHOLDERS = set(CFG["placeholders"].values())


@pytest.fixture(scope="module")
def jobs() -> list[dict]:
    return G.Grid(CFG).build()


def by_id(jobs: list[dict]) -> dict[str, dict]:
    return {j["job_id"]: j for j in jobs}


# ----------------------------------------------------------------- counts


def test_block_counts_match_plan(jobs):
    counts = G.block_counts(jobs)
    expected = {"A1": 450, "A2": 4, "A3": 60, "A4": 50, "A5": 10, "A6": 32, "A7": 10,
                "N1": 4, "N2": 16, "N3": 8, "N4": 10, "N5": 60, "S1": 50, "S2": 20, "S3": 100,
                "S4": 100, "S5lr": 6, "S5": 98, "S6": 100,
                "N6": 48,   # 50 cells minus the 2 clean-s1 cells that are N1 runs (unresolved grid)
                "N7": 550,  # SegFormer re-grid 450 + matched-rate arm 100 (no aliases)
                "N8": 150,  # 200 cells minus the 50 LVD x1 cells that are A1 runs before the LVD pick
                "N9": 550,  # the N7 layout with the Mask2Former-lite head (no aliases)
                "N10": 550,  # the N7 layout with the SAM-lite head (no aliases)
                "N11": 550,  # the N7 layout with the full Mask2Former head (matching loss)
                "N12": 280,  # realistic level LR, 200 + matched arm 80
                "N13": 45,   # F2 seed extension (3 models x HLS x 5 conditions x seeds 6-8)
                "N14": 500,  # mitigation losses (GCE, soft bootstrapping) on the A1 setting
                "N15": 550,  # the N7 layout with the SAM-pretrained mask decoder
                "D1": 450, "D2": 450, "D4": 450,   # pair datasets 225 + 25 + 50 + 150
                "D3": 475,   # dfc2020: 450 + realcov clean baseline 25
                "D6": 475,   # kuro_siwo: 450 + the 25-cell realcov clean baseline of its coverage-restricted REAL arm
                "D5": 425, "D7": 425}                                     # spacenet2 / openearthmap: no real pair
    assert counts == expected
    assert G.check_counts(jobs, CFG) == []


def test_totals(jobs):
    counts = G.block_counts(jobs)
    assert sum(counts[b] for b in G.CORE_BLOCKS) == 4427         # 3332 + N13 45 + N14 500 + N15 550 (= 4479 cells - 52 aliases)
    assert sum(counts[b] for b in G.CORE_BLOCKS if b not in ("N13", "N14", "N15")) == 3332   # 2502 + N11 550 + N12 280 (= 3384 cells - 52 aliases)
    assert sum(counts[b] for b in G.CORE_BLOCKS if b not in ("N11", "N12", "N13", "N14", "N15")) == 2502   # 1402 + N9 550 + N10 550 (= 2554 cells - 52 aliases)
    assert sum(counts[b] for b in G.CORE_BLOCKS if b not in ("N9", "N10", "N11", "N12", "N13", "N14", "N15")) == 1402   # 702 + N7 550 + N8 150 (= 1454 cells - 52 aliases)
    assert sum(counts[b] for b in G.EXTENSION_BLOCKS) == 3150    # D1..D7 + D6 / D3 realcov 25 each
    assert sum(counts[b] for b in G.CORE_BLOCKS if b not in G.DECODER_BLOCKS and b not in ("N8", "N12", "N13", "N14")) == 702   # 654 + N6 48 (= 704 cells - 2 N1 aliases)
    assert sum(counts[b] for b in G.CORE_BLOCKS if b not in ("N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14", "N15")) == 654
    assert sum(counts[b] for b in ("A1", "A2", "A3", "A4", "A5", "A6", "A7")) == 616
    # S1 50 + S2 20 + S3 100 + S4 100 + S5lr 6 + S5 98 + S6 100 (S4-S6 added later)
    assert sum(counts[b] for b in G.STRETCH_BLOCKS) == 474
    assert counts["N5"] == 60
    assert len(jobs) == 8111   # + D3 realcov 25; + N14 500 + N15 550; 3036 + N11 550 + N12 280 + D1..D7 3100 + N13 45 + D6 realcov 25


def test_a6_decomposition(jobs):
    """32 = 4 lr-pick (clean s1, x1/x3, both datasets) + 8 clean s2-5 + 10 worst + 10 second-worst."""
    a6 = [j for j in jobs if j["block"] == "A6"]
    assert all(j["model"] == "resnet50" and j["overrides"]["init"] == "random" for j in a6)
    picks = [j for j in a6 if j["seed"] == 1 and j["condition"] == "clean"]
    assert len(picks) == 4 and Counter(j["overrides"]["lr_mult"] for j in picks) == {1.0: 2, 3.0: 2}
    clean_rest = [j for j in a6 if j["seed"] > 1 and j["condition"] == "clean"]
    assert len(clean_rest) == 8
    worst = Counter(j["condition"] for j in a6 if j["condition"] != "clean")
    assert worst == {"WORST": 10, "WORST2": 10}
    for j in a6:
        if j["condition"] == "clean" and j["seed"] == 1:
            assert j["depends_on"] == []
        else:
            assert len(j["depends_on"]) == 2 and all(d.startswith("a6-r50") for d in j["depends_on"])


def test_main_grid_cells(jobs):
    a1 = [j for j in jobs if j["block"] == "A1"]
    cells = Counter((j["model"], j["dataset"], j["condition"], j["level"]) for j in a1)
    assert len(cells) == 5 * 2 * 9 and set(cells.values()) == {5}
    assert all(j["noise_seed"] == j["seed"] for j in jobs if j["level"] != "REAL")   # real pairs: noise_seed 0


def test_s3_contains_a4_arm(jobs):
    s3 = [j for j in jobs if j["block"] == "S3"]
    assert all(j["model"] == "prithvi_300m_tl" and j["lane"] == "gb10-bf16" for j in s3)
    assert sum(j["overrides"]["train_subset"] == "clean25" for j in s3) == 10


def test_s4_layout(jobs):
    """S4 = resnet50_ssl4eo x 2 datasets x 9 conditions x 5 seeds (90) + 25% clean arm (10), GB10 lane,
    no placeholders, no dependencies, est. minutes from the measured S4 factor (0.75 x gb10 row)."""
    s4 = [j for j in jobs if j["block"] == "S4"]
    assert len(s4) == 100
    assert all(j["model"] == "resnet50_ssl4eo" and j["lane"] == "gb10-bf16" for j in s4)
    assert all(j["status"] == "queued" and j["depends_on"] == [] for j in s4)
    full = [j for j in s4 if j["overrides"]["train_subset"] is None]
    cells = Counter((j["dataset"], j["condition"], j["level"]) for j in full)
    assert len(cells) == 2 * 9 and set(cells.values()) == {5}
    assert sum(j["overrides"]["train_subset"] == "clean25" and j["condition"] == "clean" for j in s4) == 10
    ids = by_id(jobs)
    assert ids["s4-r50ssl-burn-clean-s1"]["est_minutes"] == 9      # gb10 12 * 0.75 (measured timings)
    assert ids["s4-r50ssl-flair-shift-L2-s5"]["est_minutes"] == 16     # gb10 22 * 0.75 = 16.5 -> 16
    assert "s4-r50ssl-flair-clean-s1-sub25" in ids


def test_s5_layout_and_lr_pick(jobs):
    """S5lr = vitl_random x {x1, x3, x10} x clean s1 x 2 datasets (6, init random, pick arms, no deps);
    S5 = the S4 layout with init random (88 + 10 sub25 = 98; its clean s1 cell is the picked S5lr arm),
    every S5 job depends_on the 3 S5lr arms of its dataset, pro6000 lane, est. minutes from the measured
    pro6000 ViT-L minutes (burn 2.8, FLAIR-2 6.5) x 1.0."""
    ids = by_id(jobs)
    lr = [j for j in jobs if j["block"] == "S5lr"]
    assert len(lr) == 6 and all(j["model"] == "vitl_random" and j["condition"] == "clean" and j["seed"] == 1 for j in lr)
    assert all(j["overrides"]["init"] == "random" and j["depends_on"] == [] and j["status"] == "queued" for j in lr)
    assert Counter(j["overrides"]["lr_mult"] for j in lr) == {1.0: 2, 3.0: 2, 10.0: 2}
    assert {j["job_id"] for j in lr} == {f"s5lr-vitr-{d}-clean-s1-lr{m}" for d in ("burn", "flair") for m in (1, 3, 10)}
    s5 = [j for j in jobs if j["block"] == "S5"]
    assert len(s5) == 98 and all(j["model"] == "vitl_random" and j["lane"] == "pro6000-bf16" for j in s5)
    assert all(j["overrides"]["init"] == "random" and j["overrides"]["lr_mult"] == 1.0 for j in s5)
    full = [j for j in s5 if j["overrides"]["train_subset"] is None]
    cells = Counter((j["dataset"], j["condition"], j["level"]) for j in full)
    assert len(cells) == 2 * 9 and cells[("burn_scars", "clean", "clean")] == 4 and sum(cells.values()) == 88
    assert not any(j["condition"] == "clean" and j["seed"] == 1 and j["overrides"]["train_subset"] is None for j in s5)
    assert sum(j["overrides"]["train_subset"] == "clean25" for j in s5) == 10
    for j in s5:
        short = CFG["datasets"]["short"][j["dataset"]]
        assert j["depends_on"] == sorted(f"s5lr-vitr-{short}-clean-s1-lr{m}" for m in (1, 3, 10))
        assert j["status"] == "queued"
    assert ids["s5lr-vitr-burn-clean-s1-lr10"]["est_minutes"] == 3      # 2.8 -> 3
    assert ids["s5-vitr-flair-shift-L2-s2"]["est_minutes"] == 6          # 6.5 -> 6 (round half even)
    assert ids["s5-vitr-burn-clean-s1-sub25"]["est_minutes"] == 2        # 1.4 floored at the lane minimum 2
    # all 106 run_ids are distinct from each other and from every other job (no duplicate run before/after a pick)
    assert len({j["run_id"] for j in jobs}) == len(jobs)


def test_s6_layout(jobs):
    """S6 = dinov3_convnext_l, S4 layout (90 + 10), RTX 4090 lane, pretrained, no deps, measured 4090 minutes."""
    ids = by_id(jobs)
    s6 = [j for j in jobs if j["block"] == "S6"]
    assert len(s6) == 100 and all(j["model"] == "dinov3_convnext_l" and j["lane"] == "rtx4090-bf16" for j in s6)
    assert all(j["overrides"]["init"] == "pretrained" and j["depends_on"] == [] and j["status"] == "queued" for j in s6)
    full = [j for j in s6 if j["overrides"]["train_subset"] is None]
    cells = Counter((j["dataset"], j["condition"], j["level"]) for j in full)
    assert len(cells) == 2 * 9 and set(cells.values()) == {5}
    assert sum(j["overrides"]["train_subset"] == "clean25" for j in s6) == 10
    assert ids["s6-cnxl-burn-clean-s1"]["est_minutes"] == 4               # 4090 burn 4.0 x 1.0
    assert ids["s6-cnxl-flair-omission-L1-s3"]["est_minutes"] == 10       # 9.8 -> 10
    assert ids["s6-cnxl-flair-clean-s5-sub25"]["est_minutes"] == 5        # 4.9 -> 5


def test_resolve_lr_s5_applies_pick_to_s5_only(tmp_path):
    out = _generate(tmp_path)
    before = by_id(G.read_jobs(out))
    assert _run("resolve-lr", "--jobs", str(out), "--model", "vitl_random", "--lr-mult", "10", "--dataset", "flair2") == 0
    after = by_id(G.read_jobs(out))
    assert G.validate_jobs(list(after.values()), CFG) == []
    for jid, j in after.items():
        old = before[jid]
        if j["block"] == "S5" and j["dataset"] == "flair2":
            assert j["overrides"]["lr_mult"] == 10.0 and j["run_id"] != old["run_id"]
        else:
            assert j == old, jid            # S5lr arms, burn_scars S5 and every other job untouched
    assert not any(j["status"] == "cancelled" for j in after.values())
    with pytest.raises(SystemExit):
        _run("resolve-lr", "--jobs", str(out), "--model", "vitl_random", "--lr-mult", "1/3")


def test_lanes_default_scenario_3b(jobs):
    for j in jobs:
        if j["model"] in ("prithvi_300m_tl", "resnet50_ssl4eo"):
            assert j["lane"] == "gb10-bf16"
        elif j["model"] == "dinov3_convnext_l":
            assert j["lane"] == "rtx4090-bf16"
        else:
            assert j["lane"] == "pro6000-bf16"


# ----------------------------------------------------------------- schema


def test_every_job_validates(jobs):
    assert G.validate_jobs(jobs, CFG) == []
    for j in jobs:
        assert tuple(j.keys()) == G.JOB_KEYS


def test_no_duplicate_ids(jobs):
    assert len({j["run_id"] for j in jobs}) == len(jobs)
    assert len({j["job_id"] for j in jobs}) == len(jobs)


def test_depends_on_refer_to_existing_jobs(jobs):
    ids = by_id(jobs)
    for j in jobs:
        for d in j["depends_on"]:
            assert d in ids and ids[d]["seed"] == 1 and ids[d]["condition"] == "clean"


def test_lvd_depends_on_lr_pick(jobs):
    ids = by_id(jobs)
    for j in jobs:
        if j["model"] != "dinov3_lvd" or j["dataset"] == "sen1floods11":
            continue
        is_pick_arm = j["block"] == "A2" or (j["block"] == "A1" and j["seed"] == 1 and j["condition"] == "clean")
        if is_pick_arm or j["block"] in G.FIXED_LR_BLOCKS:   # N7 / N8: fixed multipliers, no pick deps
            assert j["depends_on"] == []
        else:
            short = CFG["datasets"]["short"][j["dataset"]]
            assert sorted(j["depends_on"]) == sorted([
                f"a1-lvd-{short}-clean-s1", f"a2-lvd-{short}-clean-s1-lr0.33", f"a2-lvd-{short}-clean-s1-lr3"])
            assert all(ids[d]["model"] == "dinov3_lvd" for d in j["depends_on"])


def test_run_id_is_canonical_sha1(jobs):
    g = G.Grid(CFG)
    j = jobs[0]
    mask_sha, subset_sha = g.artefact_shas(j)
    assert mask_sha is None and subset_sha is None   # unbound before bind-masks
    canon = {"model": j["model"], "dataset": j["dataset"], "condition": j["condition"], "level": j["level"],
             "seed": j["seed"], "noise_seed": j["noise_seed"],
             "overrides": {k: j["overrides"][k] for k in sorted(CFG["run_id_override_keys"])},
             "config_hash": "cfg-v1", "mask_sha": None, "subset_sha": None}
    expect = hashlib.sha1(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert j["run_id"] == expect


def test_keep_checkpoint_excluded_from_run_id(jobs):
    g = G.Grid(CFG)
    j = dict(jobs[0]); j["overrides"] = dict(j["overrides"]); j["overrides"]["keep_checkpoint"] = not j["overrides"]["keep_checkpoint"]
    assert g.run_id(j, None, None) == jobs[0]["run_id"]


def test_est_minutes_rules(jobs):
    ids = by_id(jobs)
    assert ids["a1-sat-burn-clean-s1"]["est_minutes"] == 4
    assert ids["a1-sat-flair-clean-s1"]["est_minutes"] == 7
    assert ids["s3-prithvi-burn-clean-s1"]["est_minutes"] == 12
    assert ids["s3-prithvi-flair-clean-s1"]["est_minutes"] == 22
    assert ids["a1-r50-flair-clean-s1"]["est_minutes"] == 2          # 7 * 0.1 floored at the lane minimum
    assert ids["a3-sat-flair-clean-s1-frozen"]["est_minutes"] == 3    # 7 * 0.45
    assert ids["a4-sat-flair-clean-s1-sub25"]["est_minutes"] == 4     # 7 * 0.5 -> 3.5 -> 4
    assert ids["n3-sat-flair-worst-L2-s1-ep50"]["est_minutes"] == 14  # 7 * 2


# ----------------------------------------------------------------- queue order


def seed_block_jobs(jobs: list[dict]) -> list[dict]:
    """Core jobs that live in seed blocks (tails A7/N4/N3 and stretch/N5 are ordered by the cut order)."""
    return [j for j in jobs if j["block"] in G.CORE_BLOCKS and j["block"] not in G.TAIL_OF_BLOCK
            and j["block"] not in G.INDEX_TAIL_BLOCKS]   # N7-N12 (7 /) and D1-D7 have their own index tails


def test_seed1_clean_before_any_seed1_noisy(jobs):
    core = seed_block_jobs(jobs)
    clean1 = [j["priority"] for j in core if j["seed"] == 1 and j["condition"] == "clean"
              and j["overrides"]["train_subset"] is None and not j["overrides"]["frozen_encoder"]]
    noisy1 = [j["priority"] for j in core if j["seed"] == 1 and j["condition"] != "clean"]
    assert clean1 and noisy1 and max(clean1) < min(noisy1)


def _prio(core: list[dict], **where) -> list[int]:
    out = []
    for j in core:
        if j["block"] == "A1" and j["condition"] == "clean" and where.get("kind") == "clean" and j["seed"] in where["seeds"]:
            out.append(j["priority"])
        elif j["block"] == "A1" and j["level"] == where.get("kind") and j["seed"] in where["seeds"]:
            out.append(j["priority"])
    return out


def _ablation_prio(core: list[dict]) -> list[int]:
    abl = [j["priority"] for j in core if j["block"] in ("A3", "A4", "A5", "N2")]
    abl += [j["priority"] for j in core if j["block"] == "A6" and (j["condition"] != "clean" or j["seed"] != 1)]
    return abl


def test_queue_follows_plan_b7_tiers(jobs):
    """Tiers: T0 clean s1 | T1 L2 s1, then clean s2-s5 | T2 L2 s2-s3, ablations, L1 s1-s3 |
    T3 (X7) L2 s4-s5, L1 s4-s5. In particular clean s2-s5 (never cut) run before any L1 cell and
    before L2 s2, and no L1 cell is reachable before the ranking work of T1/T2 is done."""
    core = seed_block_jobs(jobs)
    clean1 = _prio(core, kind="clean", seeds={1})
    l2s1 = _prio(core, kind="L2", seeds={1})
    clean25 = _prio(core, kind="clean", seeds={2, 3, 4, 5})
    l2s23 = _prio(core, kind="L2", seeds={2, 3})
    abl = _ablation_prio(core)
    l1s13 = _prio(core, kind="L1", seeds={1, 2, 3})
    l2s45 = _prio(core, kind="L2", seeds={4, 5})
    l1s45 = _prio(core, kind="L1", seeds={4, 5})
    assert all((clean1, l2s1, clean25, l2s23, abl, l1s13, l2s45, l1s45))
    assert max(clean1) < min(l2s1)
    assert max(l2s1) < min(clean25)
    assert max(clean25) < min(l2s23)
    assert max(l2s23) < min(abl)
    assert max(abl) < min(l1s13)
    assert max(l1s13) < min(l2s45)
    assert max(l2s45) < min(l1s45)
    # inside a tier the seed order is kept
    for kind, seeds in (("clean", (2, 3, 4, 5)), ("L2", (2, 3)), ("L1", (1, 2, 3)), ("L2", (4, 5)), ("L1", (4, 5))):
        for a, b in zip(seeds, seeds[1:]):
            assert max(_prio(core, kind=kind, seeds={a})) < min(_prio(core, kind=kind, seeds={b}))
    # lr-pick arms (A2, A6 random-init picks, N1) are P0 = T0 together with clean s1
    picks = [j["priority"] for j in jobs if j["block"] in ("A2", "N1") or (j["block"] == "A6" and j["seed"] == 1 and j["condition"] == "clean")]
    assert max(picks) < min(l2s1)


def test_tails_follow_reverse_cut_order(jobs):
    core_max = max(j["priority"] for j in seed_block_jobs(jobs))
    tail_max = {}
    tail_min = {}
    for j in jobs:
        tail = G.TAIL_OF_BLOCK.get(j["block"])
        if tail:
            tail_max[tail] = max(tail_max.get(tail, -1), j["priority"])
            tail_min[tail] = min(tail_min.get(tail, 10**9), j["priority"])
    assert core_max < tail_min["X5"]
    assert tail_max["X5"] < tail_min["X4"] < tail_max["X4"] < tail_min["X3"] < tail_max["X3"] < tail_min["X2"]
    assert tail_max["X2"] < tail_min["X1"] < tail_max["X1"] < tail_min["X0"]
    # S4, S5 (+S5lr), S6 are queued after S3 and the held N5, in reverse cut order: S6 is cut
    # first, then S5, then S4
    assert tail_max["X0"] < tail_min["X00"] < tail_max["X00"] < tail_min["X000"] < tail_max["X000"] < tail_min["X0000"]
    s5lr = [j["priority"] for j in jobs if j["block"] == "S5lr"]
    s5 = [j["priority"] for j in jobs if j["block"] == "S5"]
    assert max(s5lr) < min(s5)                 # the lr pick heads its tail


def test_longest_first_within_subtier(jobs):
    ids = by_id(jobs)
    assert ids["a1-sat-flair-clean-s1"]["priority"] < ids["a1-sat-burn-clean-s1"]["priority"] \
        < ids["a1-r50-burn-clean-s1"]["priority"]


def test_file_is_sorted_by_priority(tmp_path, jobs):
    out = tmp_path / "jobs.jsonl"
    G.write_jobs(jobs, out)
    back = G.read_jobs(out)
    assert back == jobs
    keys = [(j["priority"], j["seed"], j["job_id"]) for j in back]
    assert keys == sorted(keys)


# ----------------------------------------------------------------- placeholders / held


def test_worst_placeholders_are_held(jobs):
    ph = [j for j in jobs if j["condition"] in PLACEHOLDERS]
    assert len(ph) == 94   # A3 30 + A5 10 + A6 20 + A7 5 + N2 16 + N3 8 + N4 5
    assert all(j["status"] == "held" and j["level"] == "L2" for j in ph)
    assert Counter(j["block"] for j in ph) == {"A3": 30, "A5": 10, "A6": 20, "A7": 5, "N2": 16, "N3": 8, "N4": 5}
    assert all("worst" in j["job_id"] for j in ph)


def test_n5_held_and_other_jobs_queued(jobs):
    for j in jobs:
        if j["block"] == "N5":
            assert j["status"] == "held" and j["seed"] in (6, 7, 8)
        elif j["condition"] not in PLACEHOLDERS:
            assert j["status"] == "queued"


def test_initial_statuses_are_enqueueable(jobs):
    """The queue accepts only queued/held as the initial status."""
    assert set(j["status"] for j in jobs) <= {"queued", "held"}
    assert all(isinstance(j["depends_on"], list) for j in jobs)
    assert all(j["job_id"] and j["run_id"] and j["lane"] for j in jobs)


def test_kept_checkpoints_before_pick(jobs):
    assert sum(j["overrides"]["keep_checkpoint"] for j in jobs) == 10   # clean s1 x 5 models x 2 datasets


# ----------------------------------------------------------------- resolve-worst


def _generate(tmp_path: Path) -> Path:
    out = tmp_path / "jobs.jsonl"
    assert G.main(["--config", str(REPO / "configs" / "grid.yaml"), "generate", "--out", str(out)]) == 0
    return out


def _run(*argv: str) -> int:
    return G.main(["--config", str(REPO / "configs" / "grid.yaml"), *argv])


def test_resolve_worst_produces_valid_conditions(tmp_path):
    out = _generate(tmp_path)
    before = by_id(G.read_jobs(out))
    assert _run("resolve-worst", "--jobs", str(out), "--type", "shift", "--second", "omission",
                "--dataset", "burn_scars") == 0
    assert _run("resolve-worst", "--jobs", str(out), "--ranking", "omission,coarse,shift,boundary",
                "--dataset", "flair2") == 0
    after = G.read_jobs(out)
    res_after = G.Resolutions.load(G.resolutions_path(out))
    assert G.validate_jobs(after, CFG) == [] and G.check_counts(after, CFG, res=res_after) == []
    ids = by_id(after)
    assert not any(j["condition"] in PLACEHOLDERS for j in after)
    # N6: its worst-type L2 cells at seeds 1-2 are now N2 runs (same run_id) and leave the file
    n6_gone = {jid for jid in before if jid not in ids}
    assert n6_gone == {"n6-sat-burn-shift-L2-s1-lr0.33", "n6-sat-burn-shift-L2-s2-lr0.33",
                       "n6-sat-flair-omission-L2-s1-lr0.33", "n6-sat-flair-omission-L2-s2-lr0.33"}
    assert sum(j["block"] == "N6" for j in after) == 44
    # placeholders resolved by role and dataset; job_ids stable; run_ids changed; held -> queued
    for jid, old in before.items():
        if jid in n6_gone:
            continue
        new = ids[jid]
        if old["condition"] == "WORST":
            assert new["condition"] == {"burn_scars": "shift", "flair2": "omission"}[new["dataset"]]
            assert new["status"] == "queued" and new["run_id"] != old["run_id"]
        elif old["condition"] == "WORST2":
            assert new["condition"] == {"burn_scars": "omission", "flair2": "coarse"}[new["dataset"]]
            assert new["status"] == "queued"
        else:
            assert new["run_id"] == old["run_id"]
    # held N5 stays held; 20 kept checkpoints now (clean s1 + worst-L2 s1 per model x dataset)
    assert all(j["status"] == "held" for j in after if j["block"] == "N5")
    assert sum(j["overrides"]["keep_checkpoint"] for j in after) == 20
    kept = [j for j in after if j["overrides"]["keep_checkpoint"] and j["level"] == "L2"]
    assert all(j["condition"] == {"burn_scars": "shift", "flair2": "omission"}[j["dataset"]] for j in kept)
    # L1 of the two least-harmful types moves to the X6 tail, after every seed block; the
    # most-harmful L1 cells stay in T2 (s1-s3) / T3 (s4-s5), i.e. before every tail.
    for j in after:
        if j["block"] == "A1" and j["level"] == "L1":
            least = {"burn_scars": {"coarse", "boundary"}, "flair2": {"shift", "boundary"}}[j["dataset"]]
            if j["condition"] in least:
                assert CFG["queue"]["tails"]["X6"] <= j["priority"] < CFG["queue"]["tails"]["X5"]
            else:
                tier = "T2_L1" if j["seed"] <= 3 else "T3_L1"
                assert CFG["queue"]["tiers"][tier] <= j["priority"] < CFG["queue"]["tails"]["X6"]
    # remap log lists exactly the changed run_ids
    remap = [json.loads(l) for l in (tmp_path / "jobs.jsonl.remap.jsonl").read_text().splitlines()]
    changed = {jid for jid, old in before.items() if jid in ids and ids[jid]["run_id"] != old["run_id"]}
    assert {r["job_id"] for r in remap} == changed | n6_gone and len(remap) == 94 + 4
    assert all(r["new_run_id"] is None for r in remap if r["job_id"] in n6_gone)
    res = json.loads((tmp_path / "jobs.jsonl.resolutions.json").read_text())
    assert res["worst"] == {"burn_scars": ["shift", "omission"], "flair2": ["omission", "coarse", "shift", "boundary"]}


def test_resolve_worst_rank1_only_keeps_rank2_held(tmp_path):
    out = _generate(tmp_path)
    assert _run("resolve-worst", "--jobs", str(out), "--type", "coarse") == 0
    after = G.read_jobs(out)
    still = [j for j in after if j["condition"] in PLACEHOLDERS]
    # only A6's second-worst arm (5 seeds x 2 datasets) waits for rank 2
    assert len(still) == 10 and all(j["condition"] == "WORST2" and j["status"] == "held" for j in still)
    assert all(j["block"] == "A6" for j in still)
    assert sum(j["condition"] == "coarse" and j["level"] == "L2" and j["block"] not in ("A1", "S3", "S4", "S5", "S6", "N6")
               and j["block"] not in G.INDEX_TAIL_BLOCKS and j["block"] != "N5" for j in after) == 84   # the 84 former WORST jobs
    assert G.validate_jobs(after, CFG) == []


def test_resolve_worst_rejects_bad_type(tmp_path):
    out = _generate(tmp_path)
    with pytest.raises(SystemExit):
        _run("resolve-worst", "--jobs", str(out), "--type", "blur")
    with pytest.raises(SystemExit):
        _run("resolve-worst", "--jobs", str(out), "--type", "shift", "--second", "shift")


# ----------------------------------------------------------------- resolve-lr


def test_resolve_lr_lvd(tmp_path):
    out = _generate(tmp_path)
    before = by_id(G.read_jobs(out))
    assert _run("resolve-lr", "--jobs", str(out), "--model", "dinov3_lvd", "--lr-mult", "3") == 0
    after = G.read_jobs(out)
    assert G.validate_jobs(after, CFG) == []
    ids = by_id(after)
    for jid, j in ids.items():
        if j["block"] == "N8" and jid not in before:   # LVD x1 cells stop being A1 runs once the pick is x3
            continue
        old = before[jid]
        if j["model"] != "dinov3_lvd" or j["dataset"] == "sen1floods11":
            assert j["run_id"] == old["run_id"]
        elif j["block"] == "A2" or (j["block"] == "A1" and j["seed"] == 1 and j["condition"] == "clean"):
            assert j["overrides"]["lr_mult"] == old["overrides"]["lr_mult"]   # pick arms untouched
        elif j["block"] == "N2":
            assert j["overrides"]["lr_mult"] == pytest.approx(old["overrides"]["lr_mult"] * 3, abs=1e-3)
        elif j["block"] in G.FIXED_LR_BLOCKS:   # N7 / N8: fixed multipliers, never rescaled
            assert j == old
        else:
            assert j["overrides"]["lr_mult"] == 3.0 and j["run_id"] != old["run_id"]
    assert sum(1 for j in after if j["status"] == "cancelled") == 0
    # The kept LVD clean-s1 checkpoint moves to the picked arm (A2 lr3), away from the un-picked A1 x1 arm.
    for d, short in (("burn_scars", "burn"), ("flair2", "flair")):
        assert ids[f"a2-lvd-{short}-clean-s1-lr3"]["overrides"]["keep_checkpoint"] is True
        assert ids[f"a2-lvd-{short}-clean-s1-lr0.33"]["overrides"]["keep_checkpoint"] is False
        assert ids[f"a1-lvd-{short}-clean-s1"]["overrides"]["keep_checkpoint"] is False
        assert before[f"a1-lvd-{short}-clean-s1"]["overrides"]["keep_checkpoint"] is True
        assert before[f"a2-lvd-{short}-clean-s1-lr3"]["overrides"]["keep_checkpoint"] is False
    assert sum(j["overrides"]["keep_checkpoint"] for j in after if j["condition"] == "clean") == 10
    # keep_checkpoint is not in run_id: the A2 lr3 run_id is unchanged, so a finished pick run is still valid.
    for short in ("burn", "flair"):
        assert ids[f"a2-lvd-{short}-clean-s1-lr3"]["run_id"] == before[f"a2-lvd-{short}-clean-s1-lr3"]["run_id"]


def test_resolve_lr_lvd_x1_keeps_a1_checkpoint(tmp_path):
    out = _generate(tmp_path)
    assert _run("resolve-lr", "--jobs", str(out), "--model", "dinov3_lvd", "--lr-mult", "1") == 0
    ids = by_id(G.read_jobs(out))
    assert ids["a1-lvd-burn-clean-s1"]["overrides"]["keep_checkpoint"] is True
    assert ids["a2-lvd-burn-clean-s1-lr3"]["overrides"]["keep_checkpoint"] is False


def test_resolve_lr_a6_x1_is_noop_for_run_ids(tmp_path):
    out = _generate(tmp_path)
    before = by_id(G.read_jobs(out))
    assert _run("resolve-lr", "--jobs", str(out), "--model", "resnet50", "--lr-mult", "1") == 0
    after = by_id(G.read_jobs(out))
    assert all(after[k]["run_id"] == v["run_id"] for k, v in before.items())
    assert _run("resolve-lr", "--jobs", str(out), "--model", "resnet50", "--lr-mult", "3") == 0
    after = by_id(G.read_jobs(out))
    a6_dep = [j for j in after.values() if j["block"] == "A6" and j["depends_on"]]
    assert len(a6_dep) == 28 and all(j["overrides"]["lr_mult"] == 3.0 for j in a6_dep)
    with pytest.raises(SystemExit):
        _run("resolve-lr", "--jobs", str(out), "--model", "dofa_l", "--lr-mult", "3")
    with pytest.raises(SystemExit):
        _run("resolve-lr", "--jobs", str(out), "--model", "resnet50", "--lr-mult", "1/3")


# ----------------------------------------------------------------- bind-masks


def test_bind_masks_recomputes_run_ids(tmp_path):
    out = _generate(tmp_path)
    assert _run("resolve-worst", "--jobs", str(out), "--ranking", "shift,omission,coarse,boundary") == 0
    before = by_id(G.read_jobs(out))
    g = G.Grid(CFG, G.Resolutions.load(G.resolutions_path(out)))
    paths = sorted({p for j in g.build() for p in g.artefact_paths(j)})
    # masks: 4 types x 2 levels x 2 datasets x seeds 1-5 (80) + N5's L2 x 4 types x 2 datasets x seeds 6-8 (24)
    # + D1-D7 4 types x 2 levels x 7 datasets x seeds 1-5 (280) + 5 real pairs at REAL r0 (5) + N12 LR 4 types x 2
    # datasets x 5 seeds (40); subsets: clean25 per core dataset (2) + the fixed FLAIR-2 list (1) + 3 extension lists
    # + the Kuro Siwo real-pair coverage list (1); + the DFC2020 one (1)
    assert len(paths) == 80 + 24 + 280 + 5 + 40 + 3 + 3 + 2
    assert sum(p.startswith("masks/") for p in paths) == 429
    hashes = tmp_path / "hashes.txt"
    hashes.write_text("".join(f"{hashlib.sha256(p.encode()).hexdigest()}  {p}\n" for p in paths[1:]))
    # strict: one artefact missing -> refuses
    assert _run("bind-masks", "--jobs", str(out), str(hashes)) == 1
    assert by_id(G.read_jobs(out)) == before
    hashes.write_text("".join(f"{hashlib.sha256(p.encode()).hexdigest()}  {p}\n" for p in paths))
    assert _run("bind-masks", "--jobs", str(out), str(hashes), "--config-hash", "deadbeef") == 0
    after = G.read_jobs(out)
    assert G.validate_jobs(after, CFG) == []
    ids = by_id(after)
    assert all(ids[k]["run_id"] != v["run_id"] for k, v in before.items())   # config hash changed everything
    g2 = G.Grid(CFG, G.Resolutions.load(G.resolutions_path(out)))
    for j in after:
        mask_sha, subset_sha = g2.artefact_shas(j)
        if j["condition"] in CFG["noise_types"] or j["level"] == "REAL":   # real pairs are mask files too
            assert mask_sha == hashlib.sha256(
                f"masks/{j['dataset']}_{j['condition']}_{j['level']}_r{j['noise_seed']}.npz".encode()).hexdigest()
        else:
            assert mask_sha is None
        full = CFG["artefacts"]["subset_paths"]["full_by_dataset"]
        if j["overrides"]["train_subset"] == "clean25":
            assert subset_sha is not None
        elif j["overrides"]["train_subset"] == "realcov":   # the real-pair coverage list enters run_id instead
            assert subset_sha == hashlib.sha256(f"datasets/subsets/{j['dataset']}_realcov.json".encode()).hexdigest()
        elif j["dataset"] == "flair2":
            assert subset_sha == hashlib.sha256(b"datasets/flair2_subset_1000_250.json").hexdigest()
        elif j["dataset"] in full:   # cloudsen12 / spacenet2 / kuro_siwo fixed lists
            assert subset_sha == hashlib.sha256(full[j["dataset"]].encode()).hexdigest()
        else:
            assert subset_sha is None
    remap = [json.loads(l) for l in (tmp_path / "jobs.jsonl.remap.jsonl").read_text().splitlines()]
    assert sum(r["command"].startswith("bind-masks") for r in remap) == len(after)


def test_parse_hashes_txt_formats(tmp_path):
    sha = "a" * 64
    f = tmp_path / "h.txt"
    f.write_text(f"# comment\n{sha}  masks/x.npz\nmasks/y.npz: {sha}\n{sha} *./subsets/z.txt\n")
    assert G.parse_hashes_txt(f) == {"masks/x.npz": sha, "masks/y.npz": sha, "subsets/z.txt": sha}
    f.write_text("not a hash line\n")
    with pytest.raises(ValueError):
        G.parse_hashes_txt(f)


# ----------------------------------------------------------------- status carry-over


def test_regenerate_preserves_sticky_and_operator_statuses(tmp_path):
    out = _generate(tmp_path)
    jobs0 = G.read_jobs(out)
    for j in jobs0:
        if j["job_id"] == "a1-sat-burn-clean-s1":
            j["status"] = "done"
        if j["job_id"] == "a1-sat-burn-shift-L2-s2":
            j["status"] = "held"          # operator hold (cut), no placeholder
    G.write_jobs(jobs0, out)
    assert _run("resolve-worst", "--jobs", str(out), "--type", "shift", "--second", "omission") == 0
    ids = by_id(G.read_jobs(out))
    assert ids["a1-sat-burn-clean-s1"]["status"] == "done"
    assert ids["a1-sat-burn-shift-L2-s2"]["status"] == "held"
    assert ids["a3-sat-burn-worst-L2-s1-frozen"]["status"] == "queued"


def test_generate_refuses_to_overwrite_without_force(tmp_path):
    out = _generate(tmp_path)
    with pytest.raises(SystemExit):
        _run("generate", "--out", str(out))
    assert _run("generate", "--out", str(out), "--force", "--lane", "terramind_l=gb10-bf16") == 0
    ids = by_id(G.read_jobs(out))
    assert ids["a1-tm-burn-clean-s1"]["lane"] == "gb10-bf16" and ids["a1-tm-burn-clean-s1"]["est_minutes"] == 12
    # later resolve commands keep the lanes of the existing file
    assert _run("resolve-worst", "--jobs", str(out), "--type", "shift") == 0
    assert by_id(G.read_jobs(out))["a1-tm-burn-clean-s1"]["lane"] == "gb10-bf16"


def test_summary_and_validate_cli(capsys):
    assert _run("summary") == 0
    text = capsys.readouterr().out
    assert ("core (A1-A7, N1-N4, N6-N15): 4427 (= 4479 cells; 2 N6 cells are existing runs of other blocks, "
            "50 N8 cells are existing runs of other blocks)") in text
    assert "stretch (S1-S6): 474" in text and "extension (D1-D7): 3150" in text and "counts: OK" in text
    assert _run("validate") == 0


def test_config_hash_auto_is_per_model_dataset_pair(tmp_path):
    """bind-masks --config-hash auto stores one harness hash per (model, dataset); a job's run_id then
    depends only on its own two YAMLs (an edit to toy/sen1floods11/prithvi leaves core run_ids alone)."""
    import shutil

    from geocv.config import config_hash as harness_hash

    out = _generate(tmp_path)
    g = G.Grid(CFG, G.Resolutions.load(G.resolutions_path(out)))
    paths = sorted({p for j in g.build() for p in g.artefact_paths(j)})
    hashes = tmp_path / "hashes.txt"
    hashes.write_text("".join(f"{hashlib.sha256(p.encode()).hexdigest()}  {p}\n" for p in paths))
    assert _run("bind-masks", "--jobs", str(out), str(hashes), "--config-hash", "auto") == 0
    res = json.loads((tmp_path / "jobs.jsonl.resolutions.json").read_text())
    table = res["config_hash"]
    assert isinstance(table, dict) and table["dinov3_sat/burn_scars"] == harness_hash(REPO, "dinov3_sat", "burn_scars")
    assert table["prithvi_300m_tl/flair2"] == harness_hash(REPO, "prithvi_300m_tl", "flair2")
    assert len(set(table.values())) == len(table)
    g2 = G.Grid(CFG, G.Resolutions.load(G.resolutions_path(out)))
    assert g2.config_hash("dinov3_sat", "burn_scars") == table["dinov3_sat/burn_scars"]
    with pytest.raises(KeyError):
        g2.config_hash("nope", "burn_scars")
    jobs = by_id(G.read_jobs(out))
    # A core job's run_id is reproducible from its own pair hash with the harness formula.
    j = jobs["a1-sat-burn-clean-s1"]
    canon = {"model": j["model"], "dataset": j["dataset"], "condition": j["condition"], "level": j["level"],
             "seed": j["seed"], "noise_seed": j["noise_seed"],
             "overrides": {k: j["overrides"][k] for k in sorted(CFG["run_id_override_keys"])},
             "config_hash": table["dinov3_sat/burn_scars"], "mask_sha": None, "subset_sha": None}
    assert j["run_id"] == hashlib.sha1(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Editing a stretch-only YAML in a copy of the repo changes only that model's/dataset's hashes.
    repo2 = tmp_path / "repo2"
    shutil.copytree(REPO / "configs", repo2 / "configs")
    p = repo2 / "configs" / "datasets" / "sen1floods11.yaml"
    p.write_text(p.read_text() + "\n_later_marker: 1\n")
    table2 = G._config_hash_arg("auto", CFG, repo2)
    changed = {k for k in table if table[k] != table2[k]}
    assert changed == {k for k in table if k.endswith("/sen1floods11")}


# ----------------------------------------------------------------- S4: block filter, run_id stability


def test_generate_block_filter_and_bind_masks_keep_s4_only(tmp_path):
    out = tmp_path / "grid_s4.jsonl"
    assert _run("generate", "--out", str(out), "--block", "S4") == 0
    jobs = G.read_jobs(out)
    assert len(jobs) == 100 and {j["block"] for j in jobs} == {"S4"}
    g = G.Grid(CFG)
    paths = sorted({p for j in g.build() for p in g.artefact_paths(j)})
    hashes = tmp_path / "hashes.txt"
    hashes.write_text("".join(f"{hashlib.sha256(p.encode()).hexdigest()}  {p}\n" for p in paths))
    assert _run("bind-masks", "--jobs", str(out), str(hashes), "--config-hash", "auto") == 0
    bound = G.read_jobs(out)
    assert len(bound) == 100 and {j["block"] for j in bound} == {"S4"}
    assert all(j["mask_sha"] for j in bound if j["condition"] != "clean")
    assert _run("summary", "--jobs", str(out)) == 0
    assert _run("validate", "--jobs", str(out)) == 0
    # the same jobs, generated inside the full grid, carry the same run_ids
    full = tmp_path / "full.jsonl"
    assert _run("generate", "--out", str(full)) == 0
    assert _run("bind-masks", "--jobs", str(full), str(hashes), "--config-hash", "auto") == 0
    full_s4 = {j["job_id"]: j["run_id"] for j in G.read_jobs(full) if j["block"] == "S4"}
    assert full_s4 == {j["job_id"]: j["run_id"] for j in bound}


def test_generate_block_filter_s5_s6_files(tmp_path):
    """grid_s5.jsonl (--block S5lr --block S5: 104 jobs, deps inside the file) and grid_s6.jsonl (100) carry the
    same run_ids as the same jobs inside the full bound grid."""
    g = G.Grid(CFG)
    paths = sorted({p for j in g.build() for p in g.artefact_paths(j)})
    hashes = tmp_path / "hashes.txt"
    hashes.write_text("".join(f"{hashlib.sha256(p.encode()).hexdigest()}  {p}\n" for p in paths))
    full = tmp_path / "full.jsonl"
    assert _run("generate", "--out", str(full)) == 0
    assert _run("bind-masks", "--jobs", str(full), str(hashes), "--config-hash", "auto") == 0
    full_ids = {j["job_id"]: j for j in G.read_jobs(full)}
    for name, blocks, n in (("grid_s5.jsonl", ["S5lr", "S5"], 104), ("grid_s6.jsonl", ["S6"], 100)):
        out = tmp_path / name
        argv = ["generate", "--out", str(out)]
        for b in blocks:
            argv += ["--block", b]
        assert _run(*argv) == 0
        assert _run("bind-masks", "--jobs", str(out), str(hashes), "--config-hash", "auto") == 0
        bound = G.read_jobs(out)
        assert len(bound) == n and {j["block"] for j in bound} == set(blocks)
        ids = {j["job_id"] for j in bound}
        assert all(d in ids for j in bound for d in j["depends_on"])        # S5 deps are in the same file
        assert all(full_ids[j["job_id"]] == j for j in bound)
        assert _run("summary", "--jobs", str(out)) == 0
        assert _run("validate", "--jobs", str(out)) == 0


def test_unknown_block_filter_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run("generate", "--out", str(tmp_path / "x.jsonl"), "--block", "S9")


def test_new_model_pairs_fill_config_hash_without_moving_existing(tmp_path):
    """A per-pair config_hash table bound before S4 existed lacks resnet50_ssl4eo/*: regeneration adds
    those entries and leaves every existing entry (hence every existing run_id) unchanged."""
    from geocv.config import config_hash as harness_hash

    res = G.Resolutions(config_hash={"resnet50/burn_scars": "x" * 40})
    added = G.fill_missing_config_hashes(res, CFG, REPO)
    assert res.config_hash["resnet50/burn_scars"] == "x" * 40 and "resnet50/burn_scars" not in added
    assert res.config_hash["resnet50_ssl4eo/flair2"] == harness_hash(REPO, "resnet50_ssl4eo", "flair2")


LIVE_GRID = REPO / "fleet" / "queues" / "grid.jsonl"


@pytest.mark.skipif(not LIVE_GRID.exists() or not G.resolutions_path(LIVE_GRID).exists(),
                    reason="fleet/queues/grid.jsonl (+ resolutions) not present")
def test_existing_jobs_unchanged_by_stretch_blocks(tmp_path):
    """Regenerating the bound queue file with S4-S6 in grid.yaml changes no field of any existing job
    (run_id, priority, lane, est_minutes, status ...) and only adds jobs of the blocks it lacks (S4 100,
    S5lr 6, S5 98, S6 100; all added later)."""
    import shutil

    p = tmp_path / "grid.jsonl"
    shutil.copy(LIVE_GRID, p)
    shutil.copy(G.resolutions_path(LIVE_GRID), G.resolutions_path(p))
    old = {j["job_id"]: j for j in G.read_jobs(p)}
    added_blocks = {"S4": 100, "S5lr": 6, "S5": 98, "S6": 100}
    missing = {b: n for b, n in added_blocks.items() if not any(j["block"] == b for j in old.values())}
    if not missing:
        pytest.skip("queue file already carries S4-S6")
    jobs, mapping = G.regenerate(p, CFG, G.Resolutions.load(G.resolutions_path(p)), "test")
    new = {j["job_id"]: j for j in jobs}
    assert set(old) <= set(new)
    assert dict(Counter(new[k]["block"] for k in set(new) - set(old))) == missing
    for k, j in old.items():
        assert new[k] == j, k
    assert all(m["old_run_id"] is None for m in mapping)


# ----------------------------------------------------------------- N6 matched-lr SAT


def _bound_hashes(tmp_path: Path) -> Path:
    g = G.Grid(CFG)
    paths = sorted({p for j in g.build() for p in g.artefact_paths(j)})
    hashes = tmp_path / "hashes.txt"
    hashes.write_text("".join(f"{hashlib.sha256(p.encode()).hexdigest()}  {p}\n" for p in paths))
    return hashes


def test_n6_layout(jobs):
    """N6 = dinov3_sat x lr x1/3 x 2 datasets x (clean + 4 L2 types) x 5 seeds = 50 cells; before resolve-worst
    only the clean-s1 cells are existing runs (N1 x1/3), so 48 jobs. Explicit conditions, no deps, queued,
    pro6000 lane, measured pro6000 minutes, no kept checkpoint."""
    n6 = [j for j in jobs if j["block"] == "N6"]
    assert len(n6) == 48
    assert all(j["model"] == "dinov3_sat" and j["lane"] == "pro6000-bf16" for j in n6)
    assert all(j["status"] == "queued" and j["depends_on"] == [] for j in n6)
    assert {j["condition"] for j in n6} == {"clean", *CFG["noise_types"]}
    assert all(j["level"] == ("clean" if j["condition"] == "clean" else "L2") for j in n6)
    cells = Counter((j["dataset"], j["condition"]) for j in n6)
    assert len(cells) == 10 and cells[("burn_scars", "clean")] == 4 and cells[("flair2", "shift")] == 5
    assert all(not j["overrides"]["keep_checkpoint"] and j["overrides"]["init"] == "pretrained" for j in n6)
    ids = by_id(jobs)
    assert "n6-sat-burn-clean-s1-lr0.33" not in ids                 # = n1-sat-burn-clean-s1-lr0.33
    assert ids["n6-sat-burn-clean-s2-lr0.33"]["est_minutes"] == 3   # measured pro6000 burn 2.8
    assert ids["n6-sat-flair-shift-L2-s5-lr0.33"]["est_minutes"] == 6   # measured pro6000 FLAIR-2 6.5
    assert ids["a1-sat-burn-clean-s2"]["est_minutes"] == 4          # existing SAT jobs keep the §B4 row
    g = G.Grid(CFG)
    g.build()
    assert g.n6_aliases == {"n6-sat-burn-clean-s1-lr0.33": "n1-sat-burn-clean-s1-lr0.33",
                            "n6-sat-flair-clean-s1-lr0.33": "n1-sat-flair-clean-s1-lr0.33"}


def test_n6_lr_mult_encoding_equals_n2_and_lvd_pick(jobs):
    """lr_mult 1/3 is written exactly as in N1/N2's x1/3 arms and as the LVD pick (lr_dinov3_lvd.json: "1/3")."""
    n6 = {j["overrides"]["lr_mult"] for j in jobs if j["block"] == "N6"}
    n2 = {j["overrides"]["lr_mult"] for j in jobs if j["block"] == "N2" and "lr0.33" in j["job_id"]}
    n1 = {j["overrides"]["lr_mult"] for j in jobs if j["block"] == "N1" and "lr0.33" in j["job_id"]}
    assert n6 == n2 == n1 == {0.3333}
    assert all(j["job_id"].endswith("-lr0.33") for j in jobs if j["block"] == "N6")
    assert G.mult_float(G.parse_mult(CFG["lr_mults"]["n6"])) == 0.3333
    dec = REPO / "results" / "decisions" / "lr_dinov3_lvd.json"
    if dec.exists():
        picks = {rec["pick"] for rec in json.loads(dec.read_text()).values()}
        assert {G.parse_mult(p) for p in picks} == {G.parse_mult(CFG["lr_mults"]["n6"])}


def test_n6_queue_after_a1_before_every_cut_item(jobs):
    """Tail N6 sits after every A1 job (incl. the X6 L1 least-harmful tail) and before A7/N4, N3, S1-S6, N5."""
    n6 = [j["priority"] for j in jobs if j["block"] == "N6"]
    a1 = [j["priority"] for j in jobs if j["block"] == "A1"]
    later = [j["priority"] for j in jobs if j["block"] in ("A7", "N4", "N3", "N5") or j["block"].startswith("S")]
    assert max(a1) < min(n6) and max(n6) < min(later)
    assert CFG["queue"]["tails"]["N6"] <= min(n6) and max(n6) < CFG["queue"]["tails"]["X5"]
    by_seed = {s: [j["priority"] for j in jobs if j["block"] == "N6" and j["seed"] == s] for s in range(1, 6)}
    assert all(max(by_seed[s]) < min(by_seed[s + 1]) for s in range(1, 5))
    # resolved grid (X6 tail populated): still after the last A1 job
    res = G.Resolutions(worst={"burn_scars": ["coarse", "omission", "boundary", "shift"],
                               "flair2": ["omission", "coarse", "boundary", "shift"]})
    rj = G.Grid(CFG, res).build()
    assert max(j["priority"] for j in rj if j["block"] == "A1") < min(j["priority"] for j in rj if j["block"] == "N6")


def test_n6_untouched_by_resolve_lr_and_worst(tmp_path):
    """resolve-lr (LVD x3, A6 x3, S5 x10) never rewrites N6; resolve-worst only removes the cells that become N2
    runs (worst type, seeds 1-2), every remaining N6 job keeps its run_id."""
    out = _generate(tmp_path)
    before = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] == "N6"}
    assert _run("resolve-lr", "--jobs", str(out), "--model", "dinov3_lvd", "--lr-mult", "3") == 0
    assert _run("resolve-lr", "--jobs", str(out), "--model", "resnet50", "--lr-mult", "3") == 0
    assert _run("resolve-lr", "--jobs", str(out), "--model", "vitl_random", "--lr-mult", "10") == 0
    mid = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] == "N6"}
    assert mid == before
    assert _run("resolve-worst", "--jobs", str(out), "--ranking", "coarse,omission,boundary,shift",
                "--dataset", "burn_scars") == 0
    assert _run("resolve-worst", "--jobs", str(out), "--ranking", "omission,coarse,boundary,shift",
                "--dataset", "flair2") == 0
    after = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] == "N6"}
    assert set(before) - set(after) == {"n6-sat-burn-coarse-L2-s1-lr0.33", "n6-sat-burn-coarse-L2-s2-lr0.33",
                                        "n6-sat-flair-omission-L2-s1-lr0.33", "n6-sat-flair-omission-L2-s2-lr0.33"}
    assert all(after[k] == before[k] for k in after)
    assert len(after) == 44
    res = G.Resolutions.load(G.resolutions_path(out))
    assert G.check_counts(G.read_jobs(out), CFG, res=res) == []
    # core cells 2554 (704 + N7 550 + N8 200; + N9 550 + N10 550) minus the N6 and N8 aliases:
    # 6 + 6 resolved, 2 + 50 unresolved
    assert G.expected_counts(CFG, res)[1]["core"] == 4467 and G.expected_counts(CFG)[1]["core"] == 4427   # + N11 550 + N12 280 + N13 45


def test_n6_block_file_takes_live_resolutions_and_matches_full_grid(tmp_path):
    """Operator path: a full resolved grid.jsonl, then generate --block N6 next to it (inherits worst/lr_picks)
    and bind-masks --config-hash auto: 44 jobs (6 cells are N1/N2 runs), identical to the N6 jobs of the full grid."""
    hashes = _bound_hashes(tmp_path)
    full = tmp_path / "grid.jsonl"
    assert _run("generate", "--out", str(full)) == 0
    assert _run("bind-masks", "--jobs", str(full), str(hashes), "--config-hash", "auto") == 0
    assert _run("resolve-worst", "--jobs", str(full), "--ranking", "coarse,omission,boundary,shift",
                "--dataset", "burn_scars") == 0
    assert _run("resolve-worst", "--jobs", str(full), "--ranking", "omission,coarse,boundary,shift",
                "--dataset", "flair2") == 0
    assert _run("resolve-lr", "--jobs", str(full), "--model", "dinov3_lvd", "--lr-mult", "1/3") == 0
    out = tmp_path / "grid_n6.jsonl"
    assert _run("generate", "--block", "N6", "--out", str(out)) == 0
    assert _run("bind-masks", "--jobs", str(out), str(hashes), "--config-hash", "auto") == 0
    n6 = G.read_jobs(out)
    assert len(n6) == 44 and {j["block"] for j in n6} == {"N6"}
    full_ids = {j["job_id"]: j for j in G.read_jobs(full)}
    assert all(full_ids[j["job_id"]] == j for j in n6)
    run_ids = {j["run_id"] for j in full_ids.values() if j["block"] != "N6"}
    assert not any(j["run_id"] in run_ids for j in n6)          # never a second job for an existing run
    assert all(j["mask_sha"] for j in n6 if j["condition"] != "clean")
    assert _run("summary", "--jobs", str(out)) == 0 and _run("validate", "--jobs", str(out)) == 0
    # without a sibling grid.jsonl the block file is unresolved: 48 jobs (only the N1 clean-s1 aliases)
    lone = tmp_path / "lone" / "grid_n6.jsonl"
    assert _run("generate", "--block", "N6", "--out", str(lone)) == 0
    assert len(G.read_jobs(lone)) == 48


@pytest.mark.skipif(not LIVE_GRID.exists() or not G.resolutions_path(LIVE_GRID).exists(),
                    reason="fleet/queues/grid.jsonl (+ resolutions) not present")
def test_existing_jobs_unchanged_by_n6(tmp_path):
    """Regenerating the live bound queue file with N6 in grid.yaml changes no field of any existing job and adds
    only N6 jobs, none of which shares a run_id with an existing job."""
    import shutil

    p = tmp_path / "grid.jsonl"
    shutil.copy(LIVE_GRID, p)
    shutil.copy(G.resolutions_path(LIVE_GRID), G.resolutions_path(p))
    old = {j["job_id"]: j for j in G.read_jobs(p)}
    if any(j["block"] == "N6" for j in old.values()):
        pytest.skip("queue file already carries N6")
    res = G.Resolutions.load(G.resolutions_path(p))
    jobs, mapping = G.regenerate(p, CFG, res, "test")
    new = {j["job_id"]: j for j in jobs}
    assert set(old) <= set(new)
    for k, j in old.items():
        assert new[k] == j, k
    added = [new[k] for k in set(new) - set(old)]
    assert {j["block"] for j in added} == {"N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14", "N15", *G.EXTENSION_BLOCKS}   # same rule for every later block
    ac = G.alias_counts(CFG, res)
    assert sum(j["block"] == "N6" for j in added) == 50 - ac["N6"]
    assert sum(j["block"] == "N7" for j in added) == 550
    assert sum(j["block"] == "N8" for j in added) == 200 - ac["N8"]
    assert sum(j["block"] == "N9" for j in added) == 550 and sum(j["block"] == "N10" for j in added) == 550
    assert not {j["run_id"] for j in added} & {j["run_id"] for j in old.values()}
    assert all(m["old_run_id"] is None for m in mapping)
    assert G.validate_jobs(jobs, CFG) == []


# ----------------------------------------------------------------- N7 / N8 later blocks

LIVE_RES = {"worst": {"burn_scars": ["coarse", "omission", "boundary", "shift"],
                      "flair2": ["omission", "coarse", "boundary", "shift"]},
            "lr_picks": {"dinov3_lvd/burn_scars": "1/3", "dinov3_lvd/flair2": "1/3",
                         "resnet50/burn_scars": "1", "resnet50/flair2": "1"}}


def test_n7_layout(jobs):
    """N7 = 5 models x 2 datasets x 9 conditions x 5 seeds (450, tag segf, LVD at its fixed A1 rate x1/3) + the
    matched-rate arm SAT x1/3 / LVD x1 x 2 datasets x (clean + 4 L2) x 5 seeds (100). Every job carries
    overrides.decoder = segformer_mlp, no deps, queued, measured minutes with the lane's measured model factor."""
    n7 = [j for j in jobs if j["block"] == "N7"]
    assert len(n7) == 550
    assert all(j["overrides"]["decoder"] == "segformer_mlp" for j in n7)
    assert all(j["status"] == "queued" and j["depends_on"] == [] for j in n7)
    assert all(not j["overrides"]["keep_checkpoint"] for j in n7)
    regrid = [j for j in n7 if j["job_id"].endswith("-segf")]
    matched = [j for j in n7 if not j["job_id"].endswith("-segf")]
    assert len(regrid) == 450 and len(matched) == 100
    assert Counter(j["model"] for j in regrid) == {m: 90 for m in CFG["models"]["core"]}
    assert {j["overrides"]["lr_mult"] for j in regrid if j["model"] == "dinov3_lvd"} == {0.3333}
    assert {j["overrides"]["lr_mult"] for j in regrid if j["model"] != "dinov3_lvd"} == {1.0}
    assert Counter((j["model"], j["overrides"]["lr_mult"]) for j in matched) == {("dinov3_sat", 0.3333): 50, ("dinov3_lvd", 1.0): 50}
    assert all(j["job_id"].endswith("-segf-lr0.33") for j in matched if j["model"] == "dinov3_sat")
    assert all(j["job_id"].endswith("-segf-lr1") for j in matched if j["model"] == "dinov3_lvd")
    assert Counter((j["condition"], j["level"]) for j in regrid)[("clean", "clean")] == 50
    assert all(j["level"] == ("clean" if j["condition"] == "clean" else "L2") for j in matched)
    # no cell is an existing run: the decoder override enters every run_id
    others = {j["run_id"] for j in jobs if j["block"] != "N7"}
    assert not {j["run_id"] for j in n7} & others
    ids = by_id(jobs)
    assert ids["n7-sat-burn-clean-s1-segf"]["est_minutes"] == 3    # measured pro6000 burn 2.8
    assert ids["n7-r50-flair-clean-s1-segf"]["est_minutes"] == 7   # measured pro6000 FLAIR-2 6.5 x 1.027 (measured factor)
    assert ids["a1-r50-flair-clean-s1"]["est_minutes"] == 2        # existing R50 jobs keep the factor 0.1


def test_n7_decoder_enters_run_id_and_is_absent_elsewhere(jobs):
    for j in jobs:
        if j["block"] == "N7":
            assert j["overrides"]["decoder"] == "segformer_mlp"
        elif j["block"] in ("N9", "N10", "N11", "N15"):   # the other heads, same rule (N15)
            assert j["overrides"]["decoder"] == {"N9": "mask2former_lite", "N10": "sam_lite", "N11": "mask2former_full",
                                                 "N15": "sam_pretrained"}[j["block"]]
        elif j["block"] in G.EXTENSION_BLOCKS:   # the decoder set of the DINOv3 pair carries the key, nothing else
            assert ("decoder" in j["overrides"]) == (j["job_id"].rsplit("-", 1)[-1] in ("segf", "m2f", "sam"))
        else:
            assert "decoder" not in j["overrides"]
    g = G.Grid(CFG)
    a = by_id(jobs)["n7-sat-burn-clean-s2-segf"]
    b = dict(a, overrides={k: v for k, v in a["overrides"].items() if k != "decoder"})
    assert g.run_id(b, None, None) != a["run_id"]
    assert g.run_id(b, None, None) == by_id(jobs)["a1-sat-burn-clean-s2"]["run_id"]


def test_n8_layout_and_aliases(jobs):
    """N8 = {LVD x1, DOFA-L / TerraMind-L / ResNet-50 x1/3} x 2 datasets x (clean + 4 L2) x 5 seeds = 200 cells. Before
    the LVD pick every LVD x1 cell is an A1 run (150 jobs); with the live resolutions only the clean s1 cell (A1 x1
    pick arm) and the worst-type L2 seeds 1-2 (N2 x3 of the x1/3 pick) are: 194 jobs."""
    n8 = [j for j in jobs if j["block"] == "N8"]
    assert len(n8) == 150
    assert Counter(j["model"] for j in n8) == {"dofa_l": 50, "terramind_l": 50, "resnet50": 50}
    assert {j["overrides"]["lr_mult"] for j in n8} == {0.3333}
    assert all(j["job_id"].endswith("-lr0.33") and j["depends_on"] == [] and j["status"] == "queued" for j in n8)
    g = G.Grid(CFG)
    g.build()
    assert len(g.n8_aliases) == 50 and all(v.startswith("a1-lvd-") for v in g.n8_aliases.values())
    res = G.Resolutions.from_json(LIVE_RES)
    g2 = G.Grid(CFG, res)
    rj = g2.build()
    assert g2.n8_aliases == {"n8-lvd-burn-clean-s1-lr1": "a1-lvd-burn-clean-s1",
                             "n8-lvd-flair-clean-s1-lr1": "a1-lvd-flair-clean-s1",
                             "n8-lvd-burn-coarse-L2-s1-lr1": "n2-lvd-burn-worst-L2-s1-lr3",
                             "n8-lvd-burn-coarse-L2-s2-lr1": "n2-lvd-burn-worst-L2-s2-lr3",
                             "n8-lvd-flair-omission-L2-s1-lr1": "n2-lvd-flair-worst-L2-s1-lr3",
                             "n8-lvd-flair-omission-L2-s2-lr1": "n2-lvd-flair-worst-L2-s2-lr3"}
    n8r = [j for j in rj if j["block"] == "N8"]
    assert len(n8r) == 194 and sum(j["model"] == "dinov3_lvd" for j in n8r) == 44
    assert {j["overrides"]["lr_mult"] for j in n8r if j["model"] == "dinov3_lvd"} == {1.0}
    assert G.check_counts(rj, CFG, res=res) == []
    assert G.alias_counts(CFG, res) == {"N6": 6, "N8": 6}
    assert G.expected_counts(CFG, res)[0]["N8"] == 194 and G.expected_counts(CFG)[0]["N8"] == 150


def test_n7_n8_queue_after_every_earlier_block(jobs):
    """Index tails: N8 (22000..) runs before N7 (23000..), both after S6 (the last earlier tail), one step per cell
    in enumeration order (seed, model, dataset, condition)."""
    n7 = [j["priority"] for j in jobs if j["block"] == "N7"]
    n8 = [j["priority"] for j in jobs if j["block"] == "N8"]
    rest = [j["priority"] for j in jobs if j["block"] not in G.INDEX_TAIL_BLOCKS]
    assert max(rest) < min(n8) and max(n8) < min(n7)
    assert min(n7) == CFG["queue"]["tails"]["N7"] and max(n7) == CFG["queue"]["tails"]["N7"] + 549
    assert len(set(n7)) == 550
    assert CFG["queue"]["tails"]["N8"] <= min(n8) and max(n8) < CFG["queue"]["tails"]["N7"]
    by_seed = {s: [j["priority"] for j in jobs if j["block"] == "N7" and j["seed"] == s and j["job_id"].endswith("-segf")]
               for s in range(1, 6)}
    assert all(max(by_seed[s]) < min(by_seed[s + 1]) for s in range(1, 5))


def test_n7_n8_untouched_by_resolve_lr(tmp_path):
    """resolve-lr never rescales the fixed N7 / N8 multipliers (as N6)."""
    out = _generate(tmp_path)
    before = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] in ("N7", "N8")}
    assert _run("resolve-lr", "--jobs", str(out), "--model", "dinov3_lvd", "--lr-mult", "3") == 0
    after = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] in ("N7", "N8")}
    assert all(after[k] == before[k] for k in before if k in after)
    assert set(before) - set(after) == set()   # x3 pick: no new N8 alias
    assert all(j["overrides"]["lr_mult"] in (0.3333, 1.0) for j in after.values())


@pytest.mark.skipif(not (LIVE_GRID.parent / "grid_n7.jsonl").exists(), reason="fleet/queues/grid_n7.jsonl not present")
def test_n7_n8_fragments_match_generator(tmp_path):
    """The planned fragments regenerate from the live grid: same job ids, order and
    run_ids (the LVD re-grid cells excepted, see below), via generate --block next to grid.jsonl + bind-masks."""
    import shutil

    for name in ("grid.jsonl", "grid.jsonl.resolutions.json"):
        shutil.copy(LIVE_GRID.parent / name, tmp_path / name)
    live = {j["job_id"]: j for j in G.read_jobs(LIVE_GRID)}
    lanes = []
    for m in CFG["models"]["core"]:
        lanes += ["--lane", f"{m}={live['a1-' + CFG['models']['short'][m] + '-burn-clean-s1']['lane']}"]
    res = G.Resolutions.load(G.resolutions_path(LIVE_GRID))
    for block, fname in (("N7", "grid_n7.jsonl"), ("N8", "grid_n8.jsonl")):
        out = tmp_path / fname
        assert _run("generate", "--block", block, "--out", str(out), *lanes) == 0
        assert _run("bind-masks", str(REPO / "configs" / "hashes.txt"), "--jobs", str(out), "--config-hash", "auto") == 0
        gen = G.read_jobs(out)
        frag = G.read_jobs(LIVE_GRID.parent / fname)
        assert [j["job_id"] for j in gen] == [j["job_id"] for j in frag]
        fr = {j["job_id"]: j for j in frag}
        for j in gen:
            f = fr[j["job_id"]]
            assert (j["model"], j["dataset"], j["condition"], j["level"], j["seed"], j["mask_sha"], j["subset_sha"]) == \
                (f["model"], f["dataset"], f["condition"], f["level"], f["seed"], f["mask_sha"], f["subset_sha"])
            if j["block"] == "N8" or j["model"] != "dinov3_lvd" or not j["job_id"].endswith("-segf"):
                assert j["run_id"] == f["run_id"], j["job_id"]
        assert G.validate_jobs(gen, CFG) + G.check_counts(gen, CFG, [block], res) == []


def test_excluded_lane_is_a_schema_error(jobs):
    """lanes.exclude_models: a ViT-L job on a 12 GB lane never validates, so it is never enqueued."""
    j = dict(by_id(jobs)["n7-sat-flair-clean-s1-segf"], lane="rtx3080ti-bf16")
    assert any("excluded from lane" in e for e in G.validate_job(j, CFG))
    assert G.validate_job(dict(j, lane="pro6000-bf16"), CFG) == []
    assert G.validate_job(dict(by_id(jobs)["n7-r50-flair-clean-s1-segf"], lane="rtx3080-bf16"), CFG) == []


# ----------------------------------------------------------------- N9 / N10 decoder re-grids


def test_n9_n10_mirror_n7(jobs):
    """N9 (mask2former_lite, tag m2f) and N10 (sam_lite, tag sam) are the N7 layout cell for cell: same model, dataset,
    condition, level, seed, lr_mult, lane and est_minutes in the same order (the decoder cost is assumed as N7's until
    the Q0 probe), the job ids differ only in the tag, every run_id is new, fixed multipliers, no deps, queued."""
    n7 = [j for j in jobs if j["block"] == "N7"]
    for block, dec, tag in (("N9", "mask2former_lite", "m2f"), ("N10", "sam_lite", "sam")):
        nb = [j for j in jobs if j["block"] == block]
        assert len(nb) == 550 and all(j["overrides"]["decoder"] == dec for j in nb)
        assert all(j["status"] == "queued" and j["depends_on"] == [] and not j["overrides"]["keep_checkpoint"] for j in nb)
        key = lambda j: (j["model"], j["dataset"], j["condition"], j["level"], j["seed"], j["overrides"]["lr_mult"], j["lane"],
                         j["est_minutes"], j["mask_sha"], j["subset_sha"])
        assert [key(j) for j in nb] == [key(j) for j in n7]
        # nothing but the block prefix and the tag differ
        assert [j["job_id"].replace(block.lower() + "-", "n7-", 1).replace(f"-{tag}", "-segf", 1) for j in nb] == [j["job_id"] for j in n7]
        assert all(j["job_id"].startswith(block.lower() + "-") for j in nb)
        assert [j["priority"] - CFG["queue"]["tails"][block] for j in nb] == [j["priority"] - CFG["queue"]["tails"]["N7"] for j in n7]
        others = {j["run_id"] for j in jobs if j["block"] != block}
        assert not {j["run_id"] for j in nb} & others
        assert sum(j["job_id"].endswith(f"-{tag}") for j in nb) == 450
        assert Counter(j["model"] for j in nb) == {"dinov3_sat": 140, "dinov3_lvd": 140, "dofa_l": 90, "terramind_l": 90, "resnet50": 90}
    assert G.FIXED_LR_BLOCKS == ("N6", "N7", "N8", "N9", "N10", "N11", "N12", "N14", "N15") + G.EXTENSION_BLOCKS
    assert set(G.DECODER_BLOCKS) == {"N7", "N9", "N10", "N11", "N15"}
    assert G.check_counts(jobs, CFG) == []


def test_n9_n10_queue_after_n7(jobs):
    """Index tails: N7 (23000..) < N9 (24000..) < N10 (25000..), 550 distinct priorities each, one step per cell."""
    pri = {b: [j["priority"] for j in jobs if j["block"] == b] for b in ("N7", "N9", "N10")}
    assert max(pri["N7"]) < min(pri["N9"]) and max(pri["N9"]) < min(pri["N10"])
    for b in ("N9", "N10"):
        assert min(pri[b]) == CFG["queue"]["tails"][b] and max(pri[b]) == CFG["queue"]["tails"][b] + 549 and len(set(pri[b])) == 550


def test_n9_n10_run_ids_stable_and_n7_n8_unchanged_by_their_addition(tmp_path):
    """Adding N9 / N10 changes no N7 / N8 job (ids, order, run_ids, priorities): generate --block N7 / N8 next to a
    resolved grid.jsonl still regenerates the live fragments (see test_n7_n8_fragments_match_generator); here the
    decoder override is the only run_id input that differs between an N7 cell and its N9 / N10 twin."""
    g = G.Grid(CFG)
    jobs = g.build()
    ids = by_id(jobs)
    a = ids["n9-sat-burn-clean-s2-m2f"]
    b = ids["n10-sat-burn-clean-s2-sam"]
    c = ids["n7-sat-burn-clean-s2-segf"]
    for x, dec in ((a, "mask2former_lite"), (b, "sam_lite"), (c, "segformer_mlp")):
        twin = dict(x, overrides={**x["overrides"], "decoder": "segformer_mlp"})
        assert g.run_id(twin, None, None) == c["run_id"]
        plain = dict(x, overrides={k: v for k, v in x["overrides"].items() if k != "decoder"})
        assert g.run_id(plain, None, None) == ids["a1-sat-burn-clean-s2"]["run_id"]
    assert len({a["run_id"], b["run_id"], c["run_id"]}) == 3
    out = _generate(tmp_path)
    before = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] in ("N9", "N10")}
    assert _run("resolve-lr", "--jobs", str(out), "--model", "dinov3_lvd", "--lr-mult", "3") == 0
    after = {j["job_id"]: j for j in G.read_jobs(out) if j["block"] in ("N9", "N10")}
    assert after == before   # fixed multipliers: resolve-lr never touches them


@pytest.mark.skipif(not (LIVE_GRID.parent / "grid_n9.jsonl").exists(), reason="fleet/queues/grid_n9.jsonl not present")
def test_n9_n10_fragments_match_generator(tmp_path):
    """The N9 / N10 queue fragments regenerate from the live grid: same job ids, order, lanes, run_ids and artefact
    hashes (generate --block next to grid.jsonl + bind-masks --config-hash auto, lanes of configs/lane_assignment.yaml)."""
    import shutil

    import yaml

    for name in ("grid.jsonl", "grid.jsonl.resolutions.json"):
        shutil.copy(LIVE_GRID.parent / name, tmp_path / name)
    la = yaml.safe_load((REPO / "configs" / "lane_assignment.yaml").read_text())["assignment"]
    lanes = []
    for m, lane in la.items():
        lanes += ["--lane", f"{m}={lane}"]
    res = G.Resolutions.load(G.resolutions_path(LIVE_GRID))
    for block, fname in (("N9", "grid_n9.jsonl"), ("N10", "grid_n10.jsonl")):
        out = tmp_path / fname
        assert _run("generate", "--block", block, "--out", str(out), *lanes) == 0
        assert _run("bind-masks", str(REPO / "configs" / "hashes.txt"), "--jobs", str(out), "--config-hash", "auto") == 0
        gen = G.read_jobs(out)
        frag = G.read_jobs(LIVE_GRID.parent / fname)
        assert [j["job_id"] for j in gen] == [j["job_id"] for j in frag]
        fr = {j["job_id"]: j for j in frag}
        for j in gen:
            assert j == fr[j["job_id"]], j["job_id"]
        assert G.validate_jobs(gen, CFG) + G.check_counts(gen, CFG, [block], res) == []


# ----------------------------------------------------------------- extension blocks D1..D7, N11, N12

# sha256 over (job_id, run_id, priority, est_minutes, lane, status) of every job of every block that existed before the
# extension (A1..N10, S1..S6, N5; 3036 jobs), taken from the generator before grid.yaml gained the D, N11
# and N12 blocks. The extension must not move a single field of any of them.
PRE_EXTENSION_FINGERPRINT = (3036, "3d52e749379f0706e1a4bc364f22189db6843df9cf4a1f86e28d290221a6537a")
PRE_EXTENSION_BLOCKS = tuple(b for b in G.ALL_BLOCKS if b not in G.EXTENSION_BLOCKS and b not in ("N11", "N12", "N13", "N14", "N15"))


def test_every_existing_block_unchanged_by_extension(jobs):
    """Run_id stability of every existing block: the pre-extension fingerprint is reproduced field for field."""
    sub = [j for j in jobs if j["block"] in PRE_EXTENSION_BLOCKS]
    h = hashlib.sha256()
    for j in sorted(sub, key=lambda j: j["job_id"]):
        h.update(f"{j['job_id']} {j['run_id']} {j['priority']} {j['est_minutes']} {j['lane']} {j['status']}\n".encode())
    assert (len(sub), h.hexdigest()) == PRE_EXTENSION_FINGERPRINT


def test_d_block_layout(jobs):
    """Each D block: one extension dataset, core 225 (+ real 25 for a pair dataset) + matched arm 50 + decoder set 150;
    no placeholder, no dependency, index-tail priorities in enumeration order, fixed rates (LVD x1/3 as N7)."""
    d_blocks = CFG["blocks"]["d_blocks"]
    d_real = CFG["blocks"]["d_real"]
    for block, ds in d_blocks.items():
        bj = [j for j in jobs if j["block"] == block]
        assert bj and all(j["dataset"] == ds for j in bj)
        assert all(j["status"] == "queued" and j["depends_on"] == [] and j["condition"] not in PLACEHOLDERS for j in bj)
        core = [j for j in bj if j["overrides"].get("decoder") is None and j["level"] != "REAL"
                and not (j["job_id"].endswith("-lr0.33") or j["job_id"].endswith("-lr1"))
                and not j["job_id"].endswith("-realcov")]
        cells = Counter((j["model"], j["condition"], j["level"]) for j in core)
        assert len(cells) == 5 * 9 and set(cells.values()) == {5}
        real = [j for j in bj if j["level"] == "REAL"]
        if ds in d_real:
            assert len(real) == 25 and {j["condition"] for j in real} == {d_real[ds]}
            assert all(j["noise_seed"] == 0 and j["mask_sha"] is None and j["job_id"].endswith("-real") for j in real)
            assert Counter(j["model"] for j in real) == {m: 5 for m in CFG["blocks"]["d_models"]}
        else:
            assert real == []
        # a dataset whose pair covers part of the subset trains its REAL arm on the covered tiles and gets a
        # clean baseline on the same tiles (tag realcov); every other dataset has neither
        rc = [j for j in bj if j["job_id"].endswith("-realcov")]
        if ds in set(CFG["blocks"].get("d_realcov") or []):
            assert len(rc) == 25 and all(j["condition"] == "clean" and j["overrides"]["train_subset"] == "realcov" for j in rc)
            assert all(j["overrides"]["train_subset"] == "realcov" for j in real)
            assert max(j["priority"] for j in bj if j not in rc) < min(j["priority"] for j in rc)   # appended last
        else:
            assert rc == [] and all(j["overrides"]["train_subset"] is None for j in real)
        mlr = [j for j in bj if j["job_id"].endswith("-lr0.33") or j["job_id"].endswith("-lr1")]
        assert len(mlr) == 50 and Counter(j["model"] for j in mlr) == {"dinov3_sat": 25, "dinov3_lvd": 25}
        assert all((j["model"] == "dinov3_sat") == (j["overrides"]["lr_mult"] == 0.3333) for j in mlr)
        dec = [j for j in bj if j["overrides"].get("decoder") is not None]
        assert len(dec) == 150 and Counter(j["overrides"]["decoder"] for j in dec) == {d: 50 for d in CFG["blocks"]["d_decoders"]}
        assert {j["model"] for j in dec} == set(CFG["blocks"]["d_decoder_models"])
        assert all(j["overrides"]["lr_mult"] == (0.3333 if j["model"] == "dinov3_lvd" else 1.0) for j in core + dec)
        prios = [j["priority"] for j in sorted(bj, key=lambda j: j["priority"])]
        base = CFG["queue"]["tails"][block]
        assert prios == list(range(base, base + len(bj)))
    # queue order of the plan: real-noise datasets first (D1 < D3 < D2 < D4 < D6 < D5 < D7), then N12, then N11, after N10
    order = ["N10", "D1", "D3", "D2", "D4", "D6", "D5", "D7", "N12", "N11"]
    lo = {b: min(j["priority"] for j in jobs if j["block"] == b) for b in order}
    hi = {b: max(j["priority"] for j in jobs if j["block"] == b) for b in order}
    for a, b in zip(order, order[1:]):
        assert hi[a] < lo[b], (a, b)


def test_d_block_est_minutes_follow_extension_table(jobs):
    """D jobs take lanes.extension_minutes x the measured per-model factor (decoder factor only for mask2former_full)."""
    ids = by_id(jobs)
    ext = CFG["lanes"]["extension_minutes"]["pro6000-bf16"]
    assert ids["d1-sat-ches-clean-s1"]["est_minutes"] == round(ext["chesapeake"])          # 4.9 -> 5
    assert ids["d5-lvd-sn2-shift-L1-s3"]["est_minutes"] == round(ext["spacenet2"])          # 10.1 -> 10
    assert ids["d3-dofa-dfc-clean-s1"]["est_minutes"] == round(ext["dfc2020"] * CFG["lanes"]["measured_factors"]["pro6000-bf16"]["dofa_l"])
    assert ids["d6-sat-kuro-clean-s1-sam"]["est_minutes"] == round(ext["kuro_siwo"])        # lite heads: factor 1.0
    assert ids["n11-sat-burn-clean-s1-m2ff"]["est_minutes"] == round(2.8 * 1.3)             # full head: decoder factor 1.3
    assert ids["n7-sat-burn-clean-s1-segf"]["est_minutes"] == 3                             # unchanged


def test_n11_mirrors_n7_with_the_full_head(jobs):
    n7 = {j["job_id"].replace("-segf", ""): j for j in jobs if j["block"] == "N7"}
    n11 = {j["job_id"].replace("-m2ff", "").replace("n11-", "n7-"): j for j in jobs if j["block"] == "N11"}
    assert n7.keys() == n11.keys()
    g = G.Grid(CFG)
    for k, j in n11.items():
        a = n7[k]
        assert (j["model"], j["dataset"], j["condition"], j["level"], j["seed"], j["lane"]) == \
            (a["model"], a["dataset"], a["condition"], a["level"], a["seed"], a["lane"])
        assert j["overrides"] == {**a["overrides"], "decoder": "mask2former_full"}
        assert j["run_id"] != a["run_id"]
        twin = dict(j, overrides={**j["overrides"], "decoder": "segformer_mlp"})
        assert g.run_id(twin, None, None) == a["run_id"]


def test_n12_layout(jobs):
    """N12: 5 models x 2 datasets x 4 types x LR x 5 seeds (200) + DINOv3 matched arm at LR (80); no clean cell, no
    placeholder, LVD at x1/3, mask artefact paths at level LR (unbound until the LR masks exist)."""
    n12 = [j for j in jobs if j["block"] == "N12"]
    assert len(n12) == 280 and all(j["level"] == "LR" and j["condition"] in CFG["noise_types"] for j in n12)
    assert all(j["status"] == "queued" and j["depends_on"] == [] and j["mask_sha"] is None for j in n12)
    main = [j for j in n12 if not (j["job_id"].endswith("-lr0.33") or j["job_id"].endswith("-lr1"))]
    cells = Counter((j["model"], j["dataset"], j["condition"]) for j in main)
    assert len(cells) == 5 * 2 * 4 and set(cells.values()) == {5}
    assert all(j["overrides"]["lr_mult"] == (0.3333 if j["model"] == "dinov3_lvd" else 1.0) for j in main)
    arm = [j for j in n12 if j not in main]
    assert len(arm) == 80 and Counter(j["model"] for j in arm) == {"dinov3_sat": 40, "dinov3_lvd": 40}
    g = G.Grid(CFG)
    assert g.artefact_paths(main[0]) == [f"masks/{main[0]['dataset']}_{main[0]['condition']}_LR_r{main[0]['noise_seed']}.npz"]
    assert G.validate_jobs(n12, CFG) == []


def test_real_level_validation(jobs):
    """A REAL cell must carry a d_real condition of its dataset; a synthetic type at REAL or a real condition elsewhere fails."""
    ids = by_id(jobs)
    j = dict(ids["d1-sat-ches-nlcd-REAL-s1-real"])
    assert G.validate_job(j, CFG) == []
    bad = dict(j, condition="shift")
    assert any("REAL" in e for e in G.validate_job(bad, CFG))
    bad = dict(j, dataset="spacenet2")
    assert any("not defined for dataset" in e for e in G.validate_job(bad, CFG))
    g = G.Grid(CFG)
    assert g.artefact_paths(j) == ["masks/chesapeake_nlcd_REAL_r0.npz"]


@pytest.mark.skipif(not (LIVE_GRID.parent / "grid_d1.jsonl").exists(), reason="fleet/queues/grid_d1.jsonl not present")
def test_extension_fragments_match_generator(tmp_path):
    """The D1..D7 / N11 / N12 fragments regenerate from the live grid: same job ids, order, lanes and fields (generate --block
    next to grid.jsonl with the lanes of configs/lane_assignment.yaml, --config-hash auto, bind-masks --allow-missing: the
    masks and subset lists of the extension datasets do not exist yet, so their mask_sha / subset_sha stay null)."""
    import shutil

    import yaml

    for name in ("grid.jsonl", "grid.jsonl.resolutions.json"):
        shutil.copy(LIVE_GRID.parent / name, tmp_path / name)
    la = yaml.safe_load((REPO / "configs" / "lane_assignment.yaml").read_text())["assignment"]
    lanes = []
    for m, lane in la.items():
        lanes += ["--lane", f"{m}={lane}"]
    res = G.Resolutions.load(G.resolutions_path(LIVE_GRID))
    blocks = [(b, f"grid_{b.lower()}.jsonl") for b in list(G.EXTENSION_BLOCKS) + ["N11", "N12"]]
    for block, fname in blocks:
        out = tmp_path / fname
        assert _run("generate", "--block", block, "--out", str(out), "--config-hash", "auto", *lanes) == 0
        assert _run("bind-masks", str(REPO / "configs" / "hashes.txt"), "--jobs", str(out), "--allow-missing") == 0
        gen = G.read_jobs(out)
        frag = G.read_jobs(LIVE_GRID.parent / fname)
        assert [j["job_id"] for j in gen] == [j["job_id"] for j in frag]
        fr = {j["job_id"]: j for j in frag}
        for j in gen:
            assert j == fr[j["job_id"]], j["job_id"]
        assert G.validate_jobs(gen, CFG) + G.check_counts(gen, CFG, [block], res) == []
        if block.startswith("D"):   # placeholders until calibration / real pairs land, bound where hashes.txt has the file
            hashes = G.parse_hashes_txt(REPO / "configs" / "hashes.txt")
            g = G.Grid(CFG, res)
            for j in gen:
                paths = [p for p in g.artefact_paths(j) if p.startswith("masks/")]
                assert (j["mask_sha"] is None) == (not paths or paths[0] not in hashes), j["job_id"]


def test_n14_mitigation_block(jobs):
    """N14: 2 losses x 5 models x 2 datasets x (clean + 4 L2 types) x 5 seeds; the loss key exists only on
    N14 jobs (every earlier job dict and run_id is unchanged), LVD at x1/3, index tail 21100."""
    n14 = [j for j in jobs if j["block"] == "N14"]
    assert len(n14) == 500
    assert Counter(j["overrides"]["loss"] for j in n14) == {"gce": 250, "bootstrap": 250}
    assert all(j["job_id"].endswith(("-gce", "-boot")) for j in n14)
    cells = Counter((j["overrides"]["loss"], j["model"], j["dataset"], j["condition"], j["level"]) for j in n14)
    assert len(cells) == 2 * 5 * 2 * 5 and set(cells.values()) == {5}
    assert all(j["overrides"]["lr_mult"] == (0.3333 if j["model"] == "dinov3_lvd" else 1.0) for j in n14)
    assert all("loss" not in j["overrides"] for j in jobs if j["block"] != "N14")
    assert min(j["priority"] for j in n14) == 21100 and max(j["priority"] for j in n14) == 21599
