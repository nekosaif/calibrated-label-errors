"""``mask2former_full``: the Mask2Former head (Cheng et al. 2022) with its set loss, for the later block N11.

The forward pass is the one of ``mask2former_lite`` (``decoder_m2f.py``): FPN pixel decoder, ``dec_layers`` layers of
masked cross-attention over learned queries, a class head and a mask-embedding MLP per query, and the semantic
inference step ``log(sum_q softmax(class_q)[c] * sigmoid(mask_q))`` as per-pixel class logits, so SegModel, the
tiled inference and every metric are unchanged. Two things are added:

* **Deep supervision** -- every layer's (class logits, mask logits) pair, the initial prediction from the raw queries
  included, is kept in ``last_aux`` after a forward (the final layer last), undetached.
* **Hungarian matching set loss** (``matching_loss``) -- per image the ground-truth set is one (class, binary mask)
  per class present in the target (ignore pixels excluded from every mask and every denominator). Queries are
  matched to targets with ``scipy.optimize.linear_sum_assignment`` on the Mask2Former cost, class 2.0 x (-p_q(c)) +
  mask 5.0 x BCE + dice 5.0 x dice, with the full mask at the mask-logit resolution (targets downsampled with
  nearest) instead of sampled points. The loss is the matched cross-entropy over queries ("no object" weight 0.1
  for unmatched queries) plus the sigmoid BCE and dice losses of the matched pairs, summed over every auxiliary
  output with equal weight. ``geocv.train.GeoCVTask`` adds it to the per-pixel cross-entropy on the semantic
  logits when the decoder exposes ``matching_loss`` (opt-in by the decoder impl).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from geocv.models.decoder_m2f import Mask2FormerLiteDecoder, sine_position_embedding

CLASS_WEIGHT, MASK_WEIGHT, DICE_WEIGHT, NO_OBJECT_WEIGHT = 2.0, 5.0, 5.0, 0.1


def _hungarian(cost: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost assignment of queries (rows) to targets (columns); returns (query_idx, target_idx)."""
    from scipy.optimize import linear_sum_assignment

    c = cost.detach().float().cpu().numpy()
    c = np.nan_to_num(c, nan=1e6, posinf=1e6, neginf=-1e6)
    rows, cols = linear_sum_assignment(c)
    return rows, cols


def _dice_matrix(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Pairwise dice loss [Q, T] between sigmoid(logits) [Q, N] and binary targets [T, N] over valid pixels [N]."""
    p = logits.sigmoid() * valid
    t = targets * valid
    num = 2.0 * p @ t.t()
    den = p.sum(-1)[:, None] + t.sum(-1)[None, :]
    return 1.0 - (num + 1.0) / (den + 1.0)


def _bce_matrix(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Pairwise mean sigmoid BCE [Q, T] over valid pixels (DETR's batch_sigmoid_ce_loss form)."""
    pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction="none") * valid
    neg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none") * valid
    n = valid.sum().clamp(min=1.0)
    return (pos @ targets.t() + neg @ (1.0 - targets).t()) / n


class Mask2FormerFullDecoder(Mask2FormerLiteDecoder):
    """Mask2Former head with matching loss and deep supervision; output ``[B, num_classes, H/4, W/4]`` logits."""

    produces_logits = True

    def __init__(self, embed_dim: Sequence[int], channels: Sequence[int], num_classes: int, *, num_queries: int = 32,
                 dec_layers: int = 3, heads: int = 8, ffn_dim: int = 1024, dropout: float = 0.0, eps: float = 1e-6) -> None:
        super().__init__(embed_dim, channels, num_classes, num_queries=num_queries, dec_layers=dec_layers, heads=heads,
                         ffn_dim=ffn_dim, dropout=dropout, eps=eps)
        self.last_aux: list[tuple[torch.Tensor, torch.Tensor]] = []

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        mask_features, memory = self.pixel_decoder(feats)
        b = mask_features.shape[0]
        dtype = mask_features.dtype
        mems, poss, sizes = [], [], []
        for i, f in enumerate(memory):
            h, w = f.shape[-2:]
            sizes.append((h, w))
            mems.append(f.flatten(2).transpose(1, 2))
            pos = sine_position_embedding(h, w, self.dim, f.device, dtype) + self.level_embed[i].to(dtype)
            poss.append(pos[None].expand(b, -1, -1))
        q = self.query_feat.weight[None].expand(b, -1, -1).to(dtype)
        q_pos = self.query_pos.weight[None].expand(b, -1, -1).to(dtype)
        aux: list[tuple[torch.Tensor, torch.Tensor]] = []
        cls, masks = self.predict(q, mask_features)
        aux.append((cls, masks))
        for i, layer in enumerate(self.layers):
            k = i % len(mems)
            q = layer(q, q_pos, mems[k], poss[k], self.attention_mask(masks, sizes[k]))
            cls, masks = self.predict(q, mask_features)
            aux.append((cls, masks))
        self.last_aux = aux
        probs = cls.float().softmax(-1)[..., :-1]
        seg = torch.einsum("bqc,bqhw->bchw", probs, masks.float().sigmoid())
        return torch.log(seg + self.eps).to(dtype)

    # ---- set loss

    def _loss_one_output(self, cls: torch.Tensor, masks: torch.Tensor, targets: torch.Tensor, ignore_index: int,
                         class_weights: torch.Tensor | None) -> torch.Tensor:
        """Matched class CE + BCE + dice for one (cls [B,Q,C+1], masks [B,Q,h,w]) output."""
        cls, masks = cls.float(), masks.float()
        B, Q, _ = cls.shape
        h, w = masks.shape[-2:]
        tgt = F.interpolate(targets[:, None].float(), size=(h, w), mode="nearest")[:, 0].long()   # [B, h, w]
        no_obj = self.num_classes
        cls_target = torch.full((B, Q), no_obj, dtype=torch.long, device=cls.device)
        mask_loss = masks.new_zeros(())
        dice_loss = masks.new_zeros(())
        n_matched = 0
        logp = cls.log_softmax(-1)
        for b in range(B):
            t = tgt[b]
            valid = (t != ignore_index).reshape(-1).float()                      # [N]
            present = torch.unique(t[t != ignore_index])
            present = present[(present >= 0) & (present < self.num_classes)]
            if present.numel() == 0:
                continue
            tm = torch.stack([(t == c) for c in present]).reshape(len(present), -1).float()   # [T, N]
            ml = masks[b].reshape(Q, -1)                                            # [Q, N]
            with torch.no_grad():
                cost = (CLASS_WEIGHT * -(logp[b][:, present].exp())
                        + MASK_WEIGHT * _bce_matrix(ml, tm, valid)
                        + DICE_WEIGHT * _dice_matrix(ml, tm, valid))
            qi, ti = _hungarian(cost)
            qi_t = torch.as_tensor(qi, device=cls.device, dtype=torch.long)
            ti_t = torch.as_tensor(ti, device=cls.device, dtype=torch.long)
            cls_target[b, qi_t] = present[ti_t]
            pl, pt = ml[qi_t], tm[ti_t]                                              # [M, N]
            bce = F.binary_cross_entropy_with_logits(pl, pt, reduction="none") * valid
            mask_loss = mask_loss + bce.sum(-1).div(valid.sum().clamp(min=1.0)).sum()
            p = pl.sigmoid() * valid
            num = 2.0 * (p * pt).sum(-1)
            den = p.sum(-1) + (pt * valid).sum(-1)
            dice_loss = dice_loss + (1.0 - (num + 1.0) / (den + 1.0)).sum()
            n_matched += len(qi)
        weight = torch.ones(no_obj + 1, device=cls.device)
        if class_weights is not None:
            weight[:no_obj] = class_weights.to(cls.device).float()
        weight[no_obj] = NO_OBJECT_WEIGHT
        class_loss = F.cross_entropy(cls.reshape(B * Q, -1), cls_target.reshape(-1), weight=weight)
        n = max(1, n_matched)
        return CLASS_WEIGHT * class_loss + MASK_WEIGHT * mask_loss / n + DICE_WEIGHT * dice_loss / n

    def matching_loss(self, targets: torch.Tensor, ignore_index: int,
                      class_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Hungarian-matched set loss summed over every auxiliary output of the last forward (deep supervision)."""
        if not self.last_aux:
            raise RuntimeError("matching_loss needs a forward pass first (last_aux is empty)")
        total = self.last_aux[-1][1].new_zeros((), dtype=torch.float32)
        for cls, masks in self.last_aux:
            total = total + self._loss_one_output(cls, masks, targets, ignore_index, class_weights)
        return total
