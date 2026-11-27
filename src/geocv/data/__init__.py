"""Datasets for the harness: GEO-Bench-2 burn_scars / flair2, Sen1Floods11 (Otsu arm) and the toy set."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from geocv.config import ResolvedConfig
    from geocv.data.datamodule import GeoCVDataModule


def build_datamodule(cfg: "ResolvedConfig", *, smoke: bool = False) -> "GeoCVDataModule":
    """LightningDataModule for a resolved config (imports torch/lightning lazily)."""
    from geocv.data.datamodule import GeoCVDataModule

    return GeoCVDataModule(cfg, smoke=smoke)


__all__ = ["build_datamodule"]
