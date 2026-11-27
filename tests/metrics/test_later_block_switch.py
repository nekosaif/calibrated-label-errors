"""Later blocks N16 / N17 / N18 enter the analysis only through constants.LATER_BLOCKS_IN_ANALYSIS."""
from analysis import constants as C


def test_later_blocks_are_left_out_until_switched_in_and_n17_never_enters():
    assert C.LATER_BLOCKS == ("N16", "N17", "N18", "N19", "N20") and C.HARDWARE_REPLICATE_BLOCK == "N17"
    assert "N17" in C.EXCLUDED_BLOCKS and "N17" not in C.LATER_BLOCKS_IN_ANALYSIS and "Q0" in C.EXCLUDED_BLOCKS
    for b in C.LATER_BLOCKS:
        assert (b in C.EXCLUDED_BLOCKS) != (b in C.LATER_BLOCKS_IN_ANALYSIS)
    assert C.MATCHED_LEVEL == "LM" and C.MATCHED_LEVEL not in C.MAIN_GRID_LEVELS
    assert set(C.VARIANT_TYPES) == {"shift_fixed", "boundary_dilate"} and not set(C.VARIANT_TYPES) & set(C.NOISE_TYPES)
    assert not set(C.LATER_BLOCKS) & set(C.TREATMENT_BLOCKS)


def test_harness_and_analysis_agree_on_the_new_names():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from geocv import config as H
    from geocv.noise.rng import VARIANT_OF

    assert dict(C.VARIANT_TYPES) == VARIANT_OF and tuple(VARIANT_OF) == H.VARIANT_CONDITIONS
    assert C.MATCHED_LEVEL in H.LEVELS and set(VARIANT_OF) <= set(H.CONDITIONS)


def test_n19_is_analysed_apart_and_its_pairs_belong_to_no_other_block():
    """N19 (extension encoders on extension datasets) is analysed, kept out of paired.csv by split_later, and
    its (model, dataset) pairs exist in no other block, so is_encoder_extension_cell picks exactly its cells."""
    import json
    from pathlib import Path

    import pandas as pd

    from analysis import aggregate as A

    assert C.N19_BLOCK in C.LATER_BLOCKS_IN_ANALYSIS and C.N19_BLOCK not in C.EXCLUDED_BLOCKS
    assert C.N19_BLOCK not in C.TREATMENT_BLOCKS and set(C.N19_DATASETS) == {d for _b, d, *_ in C.EXT_DATASETS}
    main, rev = A.split_later(pd.DataFrame({"block": ["D1", "N19", "S3"], "model": ["dinov3_sat", "vitl_random", "prithvi_300m_tl"]}))
    assert list(main["block"]) == ["D1", "S3"] and list(rev["block"]) == ["N19"]
    queues = Path(__file__).resolve().parents[2] / "fleet" / "queues"
    for p in queues.glob("grid*.jsonl"):
        if p.name.endswith(".remap.jsonl"):
            continue
        for line in p.read_text().splitlines():
            j = json.loads(line)
            assert C.is_encoder_extension_cell(j["model"], j["dataset"]) == (j["block"] == "N19"), (p.name, j["job_id"])
    flags = C.n19_pair_flags()
    assert len(flags) == 28 and set(flags.values()) <= set(C.N19_FLAGS)


DECISIONS = __import__("pathlib").Path(__file__).resolve().parents[2] / "results" / "decisions"


def _queue_jobs():
    import json
    from pathlib import Path

    out = []
    for p in sorted((Path(__file__).resolve().parents[2] / "fleet" / "queues").glob("grid*.jsonl")):
        if not p.name.endswith(".remap.jsonl"):
            out += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return out


def test_n20_is_analysed_apart_and_its_variants_belong_to_no_other_block():
    """N20 (the layer ablation) is analysed, kept out of paired.csv by split_later, and every one of its runs
    carries a variant with 'layer_diag=true' that no job of another block has: no N20 run can be a duplicate of an
    analysed run (aggregate.load_runs KEY), enter an existing cell, or be the clean baseline of an existing run."""
    import pandas as pd

    from analysis import aggregate as A

    assert C.N20_BLOCK in C.LATER_BLOCKS_IN_ANALYSIS and C.N20_BLOCK not in C.EXCLUDED_BLOCKS
    assert C.N20_BLOCK not in C.TREATMENT_BLOCKS and C.OWN_VARIANT_BLOCKS == ("N20",)
    main, rev = A.split_later(pd.DataFrame({"block": ["N6", "N20", "A3"], "model": ["dinov3_sat"] * 3}))
    assert list(main["block"]) == ["N6", "A3"] and list(rev["block"]) == ["N20"]
    jobs = [j for j in _queue_jobs() if j["condition"] not in ("WORST", "WORST2")]
    lr = A.main_lr_mults(DECISIONS)     # the applied picks: DINOv3-LVD's main rate is x1/3
    rows = A.job_rows(jobs, lr)
    n20 = rows["block"] == "N20"
    assert int(n20.sum()) == 216
    assert [C.is_layer_ablation_variant(v) for v in rows["variant"]] == list(n20)
    keys = lambda d: set(map(tuple, d[A.KEY].itertuples(index=False, name=None)))      # noqa: E731
    assert not keys(rows[n20]) & keys(rows[~n20]) and len(keys(rows[n20])) == 216
    # the variant of each arm is the one constants.n20_variant names, and the arm tag is the job id's
    from analysis import pairing_audit as PA

    for r in rows[n20].itertuples():
        arm = r.job_id.rsplit("-", 1)[1]
        assert r.variant == C.n20_variant(r.model, arm) and PA.n20_arm(r.variant) == arm, r.job_id
        assert PA.arm_label("N20", r.variant, "", r.level, r.condition) == arm and PA.arm_kind("N20", arm) == arm
    assert set(C.n20_cells()["arms"]) == set(C.N20_ARMS) and len(C.n20_cells()["jobs"]) == 216


def test_n20_pairs_within_its_own_variant_and_moves_no_existing_pairing():
    """Every noisy N20 job pairs with the N20 clean job of its own variant and seed (same overrides), and the pairing of
    every other job of the DINOv3 pair on the core datasets is the same with and without the N20 jobs."""
    import json

    from analysis import aggregate as A

    jobs = [j for j in _queue_jobs() if j["model"] in C.N20_MODELS and j["dataset"] in C.N20_DATASETS
            and j["block"] not in C.EXCLUDED_BLOCKS and j["condition"] not in ("WORST", "WORST2")]
    lr = A.main_lr_mults(DECISIONS)     # the applied picks: DINOv3-LVD's main rate is x1/3
    rows = A.job_rows(jobs, lr, miou=0.5)
    rows = rows.drop_duplicates(A.KEY, keep="first")          # alias cells listed in two job files
    both, _ = A.paired_table(rows)
    alone, _ = A.paired_table(rows[rows["block"] != "N20"])
    cols = ["run_id", "clean_run_id", "baseline_variant", "arm"]
    old = both[both["block"] != "N20"][cols].fillna("").sort_values("run_id").reset_index(drop=True)
    assert old.equals(alone[cols].fillna("").sort_values("run_id").reset_index(drop=True))
    n20 = both[both["block"] == "N20"]
    ov = {j["run_id"]: j["overrides"] for j in jobs}
    block = {j["run_id"]: j["block"] for j in jobs}
    noisy = n20[n20["condition"] != "clean"]
    assert len(n20) == 216 and len(noisy) == 144 and (noisy["clean_run_id"] != "").all()
    for r in noisy.itertuples():
        assert block[r.clean_run_id] == "N20" and ov[r.clean_run_id] == ov[r.run_id] and r.baseline_variant == r.variant
    assert json.dumps(sorted(set(n20["variant"]))) == json.dumps(sorted({C.n20_variant(m, a) for m in C.N20_MODELS for a in C.N20_ARMS}))

