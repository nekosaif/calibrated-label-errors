"""Which blocks, arms and cells are finished: the reader of ``completeness.csv`` /
``pending_cells.csv``.

``analysis/pairing_audit.py`` writes the two tables from the job list and the analysed runs (its docstring defines
planned / analysed / pending). The figures ask this module instead of a list of block names:

  Completeness.load(tables)          the two CSVs of a tables directory; ``known`` is False when they are missing
  c.complete(blocks, dataset, kinds) True when every listed block has jobs and none of them (on ``dataset``, in the
                                     arm ``kinds``) is pending. A block without a job is not complete.
  c.counts(blocks, dataset, kinds)   (analysed, planned) jobs of the same selection
  c.started(blocks, ...)             at least one analysed job
  c.cell_complete(model, dataset, condition, level, variant)   no pending job in the cell or in its clean baseline
  c.arm_open(model, dataset, variant, levels)  a cell of that model, dataset and variant (at those levels) has a pending job
  c.mark(blocks, ...)                the short figure mark: "" | "PARTIAL: a of b runs" | "PLANNED: no runs yet"
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .constants import (D_REALCOV, DECODERS, EXT_DATASETS, MAIN_GRID_LEVELS, N19_BLOCK, N20_BLOCK, TREATMENT_BLOCKS,
                        SEED_EXTENSION, is_layer_ablation_variant, is_later_cell, is_encoder_extension_cell)

DECODER_BLOCKS = tuple(b for _i, b, _s, _l in DECODERS)
EXT_BLOCKS = tuple(b for b, *_ in EXT_DATASETS)
EXT_BLOCK_OF = {ds: b for b, ds, *_ in EXT_DATASETS}
ALL_TREATMENT = tuple(dict.fromkeys((*TREATMENT_BLOCKS, *EXT_BLOCKS)))
SEED_EXT_BLOCKS = tuple(SEED_EXTENSION)
# N19 (the extension encoders on the extension datasets) and N20 (the layer ablation) are known to the audit
# like every block (completeness.csv rows per dataset and arm) but are not part of ALL_TREATMENT. A figure asks for
# them by name: complete(N19_BLOCK, dataset, kinds), mark(...).
SEPARATE_BLOCKS = (N19_BLOCK, N20_BLOCK)


def real_kinds(dataset: str) -> tuple[str, ...]:
    """Arms a real-label drop on ``dataset`` rests on: the REAL arm and its clean baseline (the realcov clean runs on a
    coverage dataset, the core clean runs else)."""
    return ("real", "realcov") if dataset in D_REALCOV else ("real", "core")


class Completeness:
    def __init__(self, blocks: pd.DataFrame | None = None, cells: pd.DataFrame | None = None):
        self.known = blocks is not None
        self.blocks = blocks if blocks is not None else pd.DataFrame(
            columns=["block", "dataset", "kind", "arm", "n_planned", "n_analysed", "n_pending", "complete"])
        cells = cells if cells is not None else pd.DataFrame(columns=["model", "dataset", "condition", "level", "variant"])
        every = {tuple("" if pd.isna(x) else str(x) for x in k)
                 for k in cells[["model", "dataset", "condition", "level", "variant"]].itertuples(index=False, name=None)}
        # the pending cells of a later block (level LM, a one-sided operator variant) answer cell_complete only.
        # They share model, dataset and variant '' with the frozen grid, so in the arm-level questions below
        # (main_grid_open, arm_open, model_complete) they would turn every existing value of the dataset red.
        # the same for the N19 cells (an extension encoder on an extension dataset, variant '' or init=random):
        # a queued Prithvi cell on Chesapeake would otherwise make model_complete('prithvi_300m_tl') False and turn the
        # finished S3 tables red, and its variant-'' clean cells would read as an open main grid.
        # and for the N20 cells (the layer ablation: the DINOv3 pair on the core datasets, every variant with
        # 'layer_diag=true'): a queued N20 cell would otherwise make model_complete('dinov3_sat') False and turn every
        # finished per-model table of the DINOv3 pair red.
        self._pending_later = {k for k in every if is_later_cell(k[2], k[3]) or is_encoder_extension_cell(k[0], k[1])
                                or is_layer_ablation_variant(k[4])}
        self._pending = every - self._pending_later

    @classmethod
    def load(cls, tables: Path | None) -> "Completeness":
        if tables is None or not (Path(tables) / "completeness.csv").exists():
            return cls()
        b = pd.read_csv(Path(tables) / "completeness.csv", keep_default_na=False, na_values=[""])
        cp = Path(tables) / "pending_cells.csv"
        try:
            c = pd.read_csv(cp, keep_default_na=False, na_values=[""]) if cp.exists() else None
        except pd.errors.EmptyDataError:
            c = None
        return cls(b, c)

    # ---- selections
    def _sel(self, blocks: Iterable[str] | str, dataset: str | None = None, kinds: Iterable[str] | None = None) -> pd.DataFrame:
        blocks = [blocks] if isinstance(blocks, str) else list(blocks)
        b = self.blocks[self.blocks["block"].astype(str).isin(blocks)]
        if dataset is not None:
            b = b[b["dataset"] == dataset]
        if kinds is not None:
            b = b[b["kind"].isin(list(kinds))]
        return b

    def counts(self, blocks: Iterable[str] | str, dataset: str | None = None, kinds: Iterable[str] | None = None) -> tuple[int, int]:
        b = self._sel(blocks, dataset, kinds)
        return int(b["n_analysed"].sum()), int(b["n_planned"].sum())

    def complete(self, blocks: Iterable[str] | str, dataset: str | None = None, kinds: Iterable[str] | None = None) -> bool:
        """Every listed block finished (on ``dataset``, in ``kinds``). Unknown completeness (no table) answers True, so
        a run without the tables behaves as before."""
        if not self.known:
            return True
        names = [blocks] if isinstance(blocks, str) else list(blocks)
        for blk in names:
            b = self._sel(blk, dataset, kinds)
            if b.empty or int(b["n_planned"].sum()) == 0 or int(b["n_pending"].sum()) > 0 or not b["complete"].astype(str).str.lower().eq("true").all():
                return False
        return True

    def started(self, blocks: Iterable[str] | str, dataset: str | None = None, kinds: Iterable[str] | None = None) -> bool:
        return self.counts(blocks, dataset, kinds)[0] > 0

    def cell_complete(self, model: str, dataset: str, condition: str, level: str, variant: Any = "") -> bool:
        v = "" if variant is None or (isinstance(variant, float) and pd.isna(variant)) else str(variant)
        key = (str(model), str(dataset), str(condition), str(level), v)
        return key not in self._pending and key not in self._pending_later

    def main_grid_open(self, dataset: str | None = None, levels: Iterable[str] = MAIN_GRID_LEVELS) -> bool:
        """A main-grid cell (variant '', clean / L1 / L2) of ``dataset`` (any dataset when None) has a pending job: a
        seed-extension block is adding seeds to the frozen cells, so the statistics over them are provisional."""
        lv = set(levels)
        return any(k[4] == "" and k[3] in lv and (dataset is None or k[1] == dataset) for k in self._pending)

    def arm_open(self, model: str, dataset: str, variant: str = "", levels: Iterable[str] | None = None) -> bool:
        """A cell of ``model`` on ``dataset`` under ``variant`` (at ``levels``, any level when None) has a pending job."""
        lv = None if levels is None else set(levels)
        return any(k[0] == str(model) and k[1] == str(dataset) and k[4] == str(variant) and (lv is None or k[3] in lv)
                   for k in self._pending)

    def model_complete(self, model: str) -> bool:
        """No pending cell of ``model`` in any block (for the per-model tables that count every block)."""
        return not any(k[0] == str(model) for k in self._pending)

    def all_blocks(self) -> list[str]:
        return sorted(str(b) for b in self.blocks["block"].unique()) if len(self.blocks) else []

    def unfinished(self) -> list[str]:
        """Blocks with a pending job or without a job, sorted."""
        g = self.blocks.groupby("block")[["n_planned", "n_pending"]].sum() if len(self.blocks) else pd.DataFrame()
        return sorted(str(b) for b, r in g.iterrows() if r.n_pending > 0 or r.n_planned == 0)

    def mark(self, blocks: Iterable[str] | str, dataset: str | None = None, kinds: Iterable[str] | None = None) -> str:
        """Corner mark of a figure: '' when the selection is finished (or completeness is unknown)."""
        if not self.known or self.complete(blocks, dataset, kinds):
            return ""
        done, planned = self.counts(blocks, dataset, kinds)
        return f"PARTIAL: {done} of {planned} runs" if done else "PLANNED: no runs yet"

    def summary(self, blocks: Iterable[str] = ALL_TREATMENT) -> list[dict[str, Any]]:
        """One row per block: analysed, planned, complete (for the report)."""
        out = []
        for b in blocks:
            done, planned = self.counts(b)
            out.append(dict(block=b, n_analysed=done, n_planned=planned, complete=self.known and self.complete(b)))
        return out
