"""Encoder (TerraTorch / timm / toy) + UNet decoder segmentation models and tiled inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from torch import nn

    from geocv.config import ResolvedConfig


def build_model(cfg: "ResolvedConfig") -> "nn.Module":
    """``SegModel`` for a resolved config (encoder per ``cfg.model``, ``num_classes`` from ``cfg.data``)."""
    from geocv.models.segmodel import build_model as _build

    fb = getattr(cfg.overrides, "freeze_blocks", None)   # N20 partial freezing; None for every other job
    if fb is None:
        return _build(cfg.model, cfg.data.num_classes)
    return _build(cfg.model, cfg.data.num_classes, freeze_blocks=fb)


__all__ = ["build_model"]
