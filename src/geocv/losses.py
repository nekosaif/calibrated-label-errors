"""Noisy-label mitigation losses for block N14. Both are standard, tuning-free baselines from the noisy-label literature, applied per pixel with
the dataset's ignore index; ``overrides.loss`` picks one (None = the plain cross-entropy of every other block).

* ``gce`` -- generalized cross-entropy (Zhang and Sabuncu, NeurIPS 2018): L = (1 - p_y^q) / q, q = 0.7, a robust
  loss between CE (q -> 0) and MAE (q = 1).
* ``bootstrap`` -- soft bootstrapping (Reed et al., ICLR 2015 workshop): CE against beta * onehot(y) +
  (1 - beta) * softmax(z), beta = 0.95, the label-correction baseline; the prediction term is not detached, as in the
  original method.

Class weights (block S2) multiply the per-pixel loss of the labelled class, as in nn.CrossEntropyLoss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOSSES = (None, "gce", "bootstrap")
GCE_Q = 0.7
BOOTSTRAP_BETA = 0.95


class _PixelLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None, ignore_index: int) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None, persistent=False)
        self.ignore_index = int(ignore_index)

    def _reduce(self, per_pixel: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            w = self.weight.to(per_pixel.dtype)[target.clamp(min=0, max=self.weight.numel() - 1)] * valid
            return (per_pixel * w).sum() / w.sum().clamp(min=1e-12)
        n = valid.sum()
        return (per_pixel * valid).sum() / n.clamp(min=1)


class GeneralizedCE(_PixelLoss):
    def __init__(self, weight: torch.Tensor | None = None, ignore_index: int = 255, q: float = GCE_Q) -> None:
        super().__init__(weight, ignore_index)
        self.q = float(q)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = (target != self.ignore_index)
        t = torch.where(valid, target, torch.zeros_like(target))
        p = F.softmax(logits.float(), dim=1).gather(1, t.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        per = (1.0 - p.pow(self.q)) / self.q
        return self._reduce(per, t, valid.to(per.dtype))


class SoftBootstrap(_PixelLoss):
    def __init__(self, weight: torch.Tensor | None = None, ignore_index: int = 255, beta: float = BOOTSTRAP_BETA) -> None:
        super().__init__(weight, ignore_index)
        self.beta = float(beta)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = (target != self.ignore_index)
        t = torch.where(valid, target, torch.zeros_like(target))
        logp = F.log_softmax(logits.float(), dim=1)
        onehot = F.one_hot(t, logits.shape[1]).permute(0, 3, 1, 2).to(logp.dtype)
        soft = self.beta * onehot + (1.0 - self.beta) * logp.exp()
        per = -(soft * logp).sum(dim=1)
        return self._reduce(per, t, valid.to(per.dtype))


def make_criterion(loss: str | None, weight: torch.Tensor | None, ignore_index: int) -> nn.Module:
    if loss is None:
        return nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)
    if loss == "gce":
        return GeneralizedCE(weight, ignore_index)
    if loss == "bootstrap":
        return SoftBootstrap(weight, ignore_index)
    raise ValueError(f"unknown loss {loss!r} (one of {LOSSES})")
