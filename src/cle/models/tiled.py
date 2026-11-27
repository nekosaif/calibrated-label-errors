"""3x3 tiled inference: 224 px crops with overlap over a 512 px tile, logits averaged where crops overlap."""

from __future__ import annotations

import torch
from torch import nn


def crop_offsets(tile: int, crop: int, n: int) -> list[int]:
    """``n`` evenly spaced crop starts covering ``[0, tile)`` (512/224/3 -> 0, 144, 288)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if crop > tile:
        raise ValueError(f"crop {crop} larger than tile {tile}")
    if n == 1:
        return [0]
    if (n - 1) * crop < tile - crop:
        raise ValueError(f"{n} crops of {crop} px cannot cover a {tile} px tile")
    return [round(i * (tile - crop) / (n - 1)) for i in range(n)]


@torch.no_grad()
def tiled_logits(model: nn.Module, x: torch.Tensor, crop: int, n: int = 3) -> torch.Tensor:
    """Average the logits of the ``n x n`` crop grid over the input tile(s) ``x`` of shape (B, C, H, W)."""
    b, _, h, w = x.shape
    if h == crop and w == crop:
        return model(x)
    ys, xs = crop_offsets(h, crop, n), crop_offsets(w, crop, n)
    out: torch.Tensor | None = None
    count = torch.zeros((1, 1, h, w), device=x.device, dtype=torch.float32)
    for y0 in ys:
        for x0 in xs:
            logits = model(x[..., y0:y0 + crop, x0:x0 + crop]).float()
            if out is None:
                out = torch.zeros((b, logits.shape[1], h, w), device=x.device, dtype=torch.float32)
            out[..., y0:y0 + crop, x0:x0 + crop] += logits
            count[..., y0:y0 + crop, x0:x0 + crop] += 1
    assert out is not None
    return out / count


@torch.no_grad()
def tiled_predict(model: nn.Module, x: torch.Tensor, crop: int, n: int = 3) -> torch.Tensor:
    return tiled_logits(model, x, crop, n).argmax(1)
