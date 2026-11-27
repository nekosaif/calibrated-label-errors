"""Pairing audit: how every finished run is paired and how every unfinished job WILL be paired.

Finished runs are read exactly as ``analysis.aggregate`` reads them (``load_runs`` + ``paired_table``). The fleet DB's
unfinished jobs (queued, claimed, running, uploading, held, failed) become run rows with ``aggregate.job_rows`` (same
``variant_key`` and main learning rates) and are paired against the finished runs and each other, so a queued noisy job
whose clean run is still queued counts as paired. One row per block and arm:

  block, arm        the D-block sub-block (core / real / mlr / dec / realcov), the matched-rate arm, the N14 loss, or the
                    variant ('main' = '')
  kind              finished | queued (every unfinished status)
  n_clean, n_noisy  runs (jobs) of the arm
  n_paired, n_unpaired   noisy runs with / without a clean baseline
  n_clean_queued    (finished rows) unpaired noisy runs whose clean baseline is an unfinished job: they pair once it runs
  baseline          baseline variants used, with counts ('main' = '')
  clean_blocks      blocks of the clean runs they pair with, with counts
  setup_mismatch    paired noisy runs whose clean run has other training overrides than its own, apart from the
                    noisy-side treatments (N2's own learning rates, A5 validation labels, N3 stopping rule): must be 0.
                    An N2 run that a matched-rate arm reuses (SAT x1/3 in N6, LVD x1 in N8) is held to its rate.
  mixed_cells       cells (model, dataset, condition, level, variant) with a paired noisy run of this block and arm whose
                    paired runs use clean runs of more than one training setup (the noisy-side keys aside): must be 0.
                    One cell then mixes two baselines, e.g. an N2 run in a rate arm's cell paired at another rate.

Completeness: ``--csv`` also writes, next to the table, ``completeness.csv`` and ``pending_cells.csv``
(``completeness``), the only source of "is this block finished" for the figures (analysis/completeness.py reads
them, and a figure marks a value as partial while its block, arm or cell is unfinished). Nothing there comes from a list of block names: every job of the fleet DB that is not cancelled is
PLANNED, it is ANALYSED when its status is ``done`` and the analysis holds a run of its cell and seed, and PENDING
otherwise (queued, claimed, running, uploading, held, failed, or done on the fleet but not mirrored into ``--results``
yet). A block, an arm of it or a cell is complete when none of its jobs is pending.

  completeness.csv   one row per block, dataset and arm: kind (core / real / mlr / dec / realcov for a D block, mlr for a
                     matched-rate arm, else main), n_planned, n_analysed, n_pending, complete; a block with analysed
                     runs and no job in the DB has n_planned 0 and complete False (unknown is not final)
  pending_cells.csv  the cells (model, dataset, condition, level, variant) with a pending job, or with a noisy job whose
                     clean baseline (same seed) is pending: n_pending, n_clean_pending, blocks

Run: ``python -m analysis.pairing_audit --results results/ours --db fleet/fleet.db --decisions results/decisions``
(read-only: the DB is opened with ``mode=ro``; ``--csv`` writes the table).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from . import aggregate as A
from .constants import EXCLUDED_BLOCKS, EXT_DATASETS, N19_BLOCK, N20_ARMS, N20_BLOCK, N20_DEPTH, OWN_VARIANT_BLOCKS, REAL_LEVEL

UNFINISHED = ("queued", "claimed", "running", "uploading", "held", "failed")
FINAL = ("done", "cancelled")   # a job in any other status still has to run (completeness)
NOISY_SIDE = {"keep_checkpoint", "val_labels", "early_stopping", "max_epochs"}
D_BLOCKS = {b for b, *_ in EXT_DATASETS}
# Blocks with the D-block design and its arm labels (core / real / realcov): the D blocks and N19 (the extension
# encoders on the extension datasets), so completeness.csv has one N19 row per dataset and arm.
D_DESIGN_BLOCKS = D_BLOCKS | {N19_BLOCK}


def db_jobs(db: Path, statuses: tuple[str, ...] | None = UNFINISHED) -> list[dict[str, Any]]:
    """Jobs of the fleet DB with one of ``statuses`` (None = every status; read-only), excluding the probe blocks."""
    con = sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True, timeout=30)
    try:
        con.row_factory = sqlite3.Row
        sql = "SELECT job_id, run_id, block, model, dataset, condition, level, seed, noise_seed, overrides, status FROM jobs"
        if statuses is None:
            rows = [dict(r) for r in con.execute(sql)]
        else:
            q = ",".join("?" * len(statuses))
            rows = [dict(r) for r in con.execute(f"{sql} WHERE status IN ({q})", statuses)]
    finally:
        con.close()
    for r in rows:
        r["overrides"] = json.loads(r["overrides"] or "{}")
    return [r for r in rows if r["block"] not in EXCLUDED_BLOCKS]


def arm_label(block: str, variant: str, arm: str, level: str, condition: str) -> str:
    """Sub-block of a D block (or of N19, which has the D-block design), else the matched-rate arm, the N14 loss or the
    variant."""
    if block in D_DESIGN_BLOCKS:
        if level == REAL_LEVEL:
            return "real"
        if "decoder=" in variant:
            return "dec"
        if arm:
            return "mlr"
        if "train_subset=realcov" in variant and condition == "clean":
            return "realcov"
        return "core"
    if block == N20_BLOCK:   # the layer ablation's arms by trainable transformer blocks (t00 frozen .. t24 all)
        return n20_arm(variant)
    if arm:
        return f"{arm} ({variant})"
    if variant.startswith("loss="):
        return variant
    return variant or "main"


def n20_arm(variant: str) -> str:
    """Arm tag of an N20 variant (constants.N20_ARMS): t00 frozen encoder, t06 / t12 partial freezing, t24 all trainable."""
    parts = dict(p.split("=", 1) for p in variant.split(";") if "=" in p)
    if parts.get("frozen_encoder") == "true":
        n = 0
    elif "freeze_blocks" in parts:
        n = N20_DEPTH - int(parts["freeze_blocks"])
    else:
        n = N20_DEPTH
    return next((a for a, k in N20_ARMS.items() if k == n), f"t{n:02d}")


CELL = ["model", "dataset", "condition", "level", "variant"]


def clean_setup(ov: dict[str, Any]) -> str:
    """Training setup of a clean run as a key: its overrides without the noisy-side keys."""
    return json.dumps({k: v for k, v in ov.items() if k not in NOISY_SIDE}, sort_keys=True)


def mixed_cells(p: pd.DataFrame, ov: dict[str, dict[str, Any]]) -> set[tuple[Any, ...]]:
    """Cells whose paired noisy runs use clean runs of more than one training setup (clean_setup)."""
    noisy = p[(p["condition"] != "clean") & (p["clean_run_id"].astype(str) != "")]
    if noisy.empty:
        return set()
    setup = noisy["clean_run_id"].map(lambda c: clean_setup(ov[str(c)]))
    n = setup.groupby([noisy[k].fillna("") for k in CELL]).nunique()
    return {k for k, v in n.items() if v > 1}


def _summarise(p: pd.DataFrame, kind: str, ov: dict[str, dict[str, Any]], blocks: dict[str, str],
               only: set[str] | None = None, later: set[str] | None = None) -> pd.DataFrame:
    p = p.copy()
    p["arm"] = p["arm"].fillna("")
    p["label"] = [arm_label(str(b), str(v), str(a), str(lv), str(c))
                  for b, v, a, lv, c in zip(p["block"], p["variant"].fillna(""), p["arm"], p["level"], p["condition"])]
    mixed = mixed_cells(p, ov)   # over every run of p (finished and queued), before ``only`` narrows the rows
    if only is not None:
        p = p[p["run_id"].isin(only)]
    rows = []
    for (block, label), g in p.groupby(["block", "label"], sort=True):
        noisy = g[g["condition"] != "clean"]
        paired = noisy[noisy["clean_run_id"].astype(str) != ""]
        mism = 0
        for r in paired.itertuples():
            a = {k: v for k, v in ov[r.run_id].items() if k not in NOISY_SIDE}
            c = {k: v for k, v in ov[r.clean_run_id].items() if k not in NOISY_SIDE}
            if r.block == "N2" and not r.arm:   # N2's own noisy-lr runs; the ones N6 / N8 reuse keep their rate
                a.pop("lr_mult", None)
                c.pop("lr_mult", None)
            mism += a != c
        cells = {tuple("" if pd.isna(x) else x for x in k) for k in paired[CELL].itertuples(index=False, name=None)}
        base = Counter((str(v) or "main") for v in paired["baseline_variant"].fillna(""))
        cb = Counter(blocks.get(str(x), "?") for x in paired["clean_run_id"])
        rows.append(dict(block=block, arm=label, kind=kind, n_clean=int((g["condition"] == "clean").sum()),
                         n_noisy=len(noisy), n_paired=len(paired), n_unpaired=len(noisy) - len(paired),
                         n_clean_queued=int(noisy["run_id"].isin(later or set()).sum()),
                         baseline="; ".join(f"{k} x{n}" for k, n in sorted(base.items())),
                         clean_blocks="; ".join(f"{k} x{n}" for k, n in sorted(cb.items())), setup_mismatch=mism,
                         mixed_cells=len(cells & mixed)))
    return pd.DataFrame(rows)


def audit(results: Path, db: Path | None, decisions: Path | None) -> tuple[pd.DataFrame, list[str]]:
    runs, warns = A.load_runs(results, db_path=db, decisions=decisions)
    fin = runs[runs["analysis"].astype(bool)].copy()
    lr = A.main_lr_mults(decisions)
    future = db_jobs(db) if db is not None and Path(db).exists() else []
    done_ids = set(fin["run_id"])
    future = [j for j in future if j["run_id"] not in done_ids]
    syn = A.job_rows(future, lr)
    ov = {**dict(zip(fin["run_id"], fin["overrides"].map(json.loads))), **dict(zip(syn["run_id"], syn["overrides"].map(json.loads)))}
    blocks = {**dict(zip(fin["run_id"], fin["block"].astype(str))), **dict(zip(syn["run_id"], syn["block"].astype(str)))}
    p_fin, w1 = A.paired_table(fin)
    both = pd.concat([fin, syn], ignore_index=True)
    p_all, _w2 = A.paired_table(both)
    unpaired_now = set(p_fin.loc[(p_fin["condition"] != "clean") & (p_fin["clean_run_id"].astype(str) == ""), "run_id"])
    later = unpaired_now & set(p_all.loc[p_all["clean_run_id"].astype(str) != "", "run_id"])
    out = pd.concat([_summarise(p_fin, "finished", ov, blocks, later=later),
                     _summarise(p_all, "queued", ov, blocks, only=set(syn["run_id"]))], ignore_index=True)
    out = out.sort_values(["block", "arm", "kind"]).reset_index(drop=True)
    # distinct cells (a mixed cell is counted on the row of every block and arm with a run in it)
    out.attrs["mixed_cells"] = len(mixed_cells(p_all, ov))
    return out, warns + w1


COMPLETENESS_COLS = ["block", "dataset", "kind", "arm", "n_planned", "n_analysed", "n_pending", "complete"]
PENDING_COLS = [*CELL, "n_pending", "n_clean_pending", "blocks"]
RUN_KEY = [*CELL, "seed"]


def arm_kind(block: str, label: str) -> str:
    """Coarse arm of a block for completeness queries: the D-block sub-block, the N20 arm tag, 'mlr' for a matched-rate arm,
    else 'main'."""
    if block in D_DESIGN_BLOCKS or block == N20_BLOCK:   # N20: the arm tag (t00 / t06 / t12 / t24)
        return label
    return "mlr" if "matched lr" in label else "main"


def completeness(runs: pd.DataFrame, jobs: list[dict[str, Any]], lr: dict[tuple[str, str], float] | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(completeness table, pending cells) from the analysed runs (``aggregate.load_runs`` rows with ``analysis``) and
    EVERY job of the fleet DB (``db_jobs(db, None)``). See the module docstring. A job is matched to the analysis by its
    cell and seed (``aggregate.variant_key`` of its overrides, as a finished run gets it), not by run_id: a run directory
    can carry another run_id than the DB's job (re-enqueued blocks)."""
    fin = runs[runs["analysis"].astype(bool)] if len(runs) else runs
    fin_keys = {tuple(k) for k in fin[RUN_KEY].fillna("").astype({"seed": int}).itertuples(index=False, name=None)} if len(fin) else set()
    jobs = [j for j in jobs if j.get("status") != "cancelled" and j["block"] not in EXCLUDED_BLOCKS]
    syn = A.job_rows(jobs, lr)
    rows, cell_rows = [], []
    if len(syn):
        syn["status"] = [str(j.get("status", "")) for j in jobs]
        syn["arm_"] = [A.matched_arm(b, m, v) for b, m, v in zip(syn["block"], syn["model"], syn["variant"])]
        syn["label"] = [arm_label(str(b), str(v), str(a), str(lv), str(c))
                        for b, v, a, lv, c in zip(syn["block"], syn["variant"], syn["arm_"], syn["level"], syn["condition"])]
        syn["key"] = [tuple(k) for k in syn[RUN_KEY].astype({"seed": int}).itertuples(index=False, name=None)]
        syn["pending"] = [(st not in FINAL) or (k not in fin_keys) for st, k in zip(syn["status"], syn["key"])]
        # the clean baseline of a noisy job: same model, dataset and seed at the baseline variant (aggregate.paired_table)
        clean_pending = {(r.model, r.dataset, r.variant, int(r.seed)) for r in syn.itertuples() if r.condition == "clean" and r.pending}
        syn["clean_pending"] = [r.condition != "clean" and
                                (r.model, r.dataset, r.variant if (r.arm_ or str(r.block) in OWN_VARIANT_BLOCKS)
                                 else A.baseline_variant(r.variant), int(r.seed)) in clean_pending for r in syn.itertuples()]
        for (block, ds, label), g in syn.groupby(["block", "dataset", "label"], sort=True):
            rows.append(dict(block=block, dataset=ds, kind=arm_kind(str(block), str(label)), arm=label, n_planned=len(g),
                             n_analysed=int((~g["pending"]).sum()), n_pending=int(g["pending"].sum()),
                             complete=not bool(g["pending"].any())))
        bad = syn[syn["pending"] | syn["clean_pending"]]
        for key, g in bad.groupby(CELL, sort=True):
            cell_rows.append(dict(zip(CELL, key), n_pending=int(g["pending"].sum()), n_clean_pending=int(g["clean_pending"].sum()),
                                  blocks=",".join(sorted(set(g["block"].astype(str))))))
    known = {r["block"] for r in rows}
    if len(fin):   # analysed runs of a block the DB does not know (a stale DB): never final
        orphan = fin[~fin["block"].astype(str).isin(known) & ~fin["block"].astype(str).isin(EXCLUDED_BLOCKS)]
        for (block, ds), g in orphan.groupby(["block", "dataset"], sort=True):
            rows.append(dict(block=str(block), dataset=ds, kind="unknown", arm="not in the fleet DB", n_planned=0,
                             n_analysed=len(g), n_pending=0, complete=False))
            for key, gg in g.groupby(CELL, sort=True, dropna=False):
                cell_rows.append(dict(zip(CELL, ("" if pd.isna(x) else x for x in key)), n_pending=0, n_clean_pending=0,
                                      blocks=str(block)))
    return (pd.DataFrame(rows, columns=COMPLETENESS_COLS).sort_values(["block", "dataset", "arm"]).reset_index(drop=True),
            pd.DataFrame(cell_rows, columns=PENDING_COLS))


def completeness_from(results: Path, db: Path | None, decisions: Path | None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """``completeness`` of a results directory and a fleet DB; None without a DB (completeness then stays unknown)."""
    if db is None or not Path(db).exists():
        return None
    runs, _w = A.load_runs(results, db_path=db, decisions=decisions)
    return completeness(runs, db_jobs(db, None), A.main_lr_mults(decisions))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/ours"))
    ap.add_argument("--db", type=Path, default=Path("fleet/fleet.db"))
    ap.add_argument("--decisions", type=Path, default=Path("results/decisions"))
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args(argv)
    table, warns = audit(args.results, args.db, args.decisions)
    if args.csv:
        table.to_csv(args.csv, index=False)
        comp = completeness_from(args.results, args.db, args.decisions)
        for name in ("completeness.csv", "pending_cells.csv"):   # never leave a stale answer next to a run without a DB
            (args.csv.parent / name).unlink(missing_ok=True)
        if comp is not None:
            comp[0].to_csv(args.csv.parent / "completeness.csv", index=False)
            comp[1].to_csv(args.csv.parent / "pending_cells.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 90):
        print(table.to_string(index=False))
    unpaired = [w for w in warns if "no clean baseline" in w]
    if args.csv and comp is not None:
        blk = comp[0].groupby("block")[["n_planned", "n_analysed", "n_pending"]].sum()
        open_ = blk[(blk.n_pending > 0) | (blk.n_planned == 0)]
        print(f"\ncompleteness: {len(blk) - len(open_)} of {len(blk)} blocks complete; unfinished: "
              + (", ".join(f"{b} {int(r.n_analysed)}/{int(r.n_planned)}" for b, r in open_.iterrows()) or "none")
              + f"; {len(comp[1])} pending cells")
    elif args.csv:
        print(f"\ncompleteness: unknown (no fleet DB at {args.db}); completeness.csv not written")
    print(f"\n{int(table.n_noisy.sum())} noisy runs or jobs, {int(table.n_unpaired.sum())} unpaired "
          f"({int(table.n_clean_queued.sum())} of them with their clean run queued), "
          f"{int(table.setup_mismatch.sum())} paired with a clean run of another setup, "
          f"{table.attrs.get('mixed_cells', 0)} cell(s) mixing two clean setups; {len(unpaired)} finished noisy runs "
          "without a clean baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
