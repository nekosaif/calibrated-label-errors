"""``mask2former_lite``: a Mask2Former-style query-based mask decoder (Cheng et al. 2022) sized for this study, for the
later block N9. Pure PyTorch, no new dependency.

Design (the semantic-segmentation reduction of Mask2Former):

* **Pixel decoder** -- a light FPN over the 4-level pyramid (strides 4/8/16/32): 1x1 laterals to ``embed`` (256)
  channels, top-down nearest upsampling and addition, one 3x3 conv on the stride-4 sum that gives the per-pixel
  *mask features* (``embed`` channels at stride 4). The stride-8/16/32 sums are the multi-scale memory of the
  transformer decoder, each with a sinusoidal 2-D position embedding and a learned level embedding.
* **Transformer decoder** -- ``num_queries`` learnable query features and query position embeddings, ``dec_layers``
  (3) layers of *masked cross-attention* to the stride-32, 16 and 8 memory in turn (round robin, as in Mask2Former),
  each followed by self-attention over the queries and an FFN (pre-norm, as in Mask2Former). The attention mask of layer
  l is the mask prediction of layer l-1 thresholded at 0.5 (sigmoid), resized to the memory resolution; a query
  whose mask would exclude every pixel attends to all of them (the guard of Mask2Former). The first layer uses the mask
  predicted from the initial queries.
* **Heads** -- a linear class head per query over ``num_classes + 1`` (the extra entry is "no object") and a 3-layer
  MLP mask embedding; mask logits are the dot product of the mask embedding with the mask features.
* **Semantic inference** -- Mask2Former's semantic step: per-pixel class scores
  ``s[b, c, h, w] = sum_q softmax(class_q)[c] * sigmoid(mask_q)[h, w]`` over the real classes. The decoder returns
  ``log(s + eps)`` as per-pixel class logits, so a softmax over them is exactly the normalised mixture
  ``s_c / sum_c' s_c'`` and the harness's cross-entropy and mIoU path stays unchanged. There is **no Hungarian
  matching loss** and no deep supervision: the queries are trained only through this per-pixel cross-entropy.

Parameter count (embed 256, FFN 1024, 3 layers, 32 queries, 13 classes) over the ViT-L pyramid (4 x 1024 channels):
about 5 M; over ResNet-50's (256/512/1024/2048) about 5 M (``count_params`` in the harness tests prints it).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def sine_position_embedding(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype,
                            temperature: float = 10000.0) -> torch.Tensor:
    """Sinusoidal 2-D position embedding, ``[h * w, dim]`` (DETR / Mask2Former ``PositionEmbeddingSine``, normalised)."""
    half = dim // 2
    y = torch.arange(1, h + 1, device=device, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(1, w + 1, device=device, dtype=torch.float32)[None, :].expand(h, w)
    y = y / (h + 1e-6) * 2 * math.pi
    x = x / (w + 1e-6) * 2 * math.pi
    freq = temperature ** (2 * (torch.arange(half, device=device, dtype=torch.float32) // 2) / half)
    px = x[..., None] / freq
    py = y[..., None] / freq
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=-1).flatten(-2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=-1).flatten(-2)
    return torch.cat((py, px), dim=-1).reshape(h * w, dim).to(dtype)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int) -> None:
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x) if i == len(self.layers) - 1 else F.relu(layer(x))
        return x


class _DecoderLayer(nn.Module):
    """One Mask2Former decoder layer: masked cross-attention, self-attention, FFN (pre-norm)."""

    def __init__(self, dim: int, heads: int, ffn: int, dropout: float) -> None:
        super().__init__()
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(ffn, dim))
        self.norm_cross, self.norm_self, self.norm_ffn = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, q_pos: torch.Tensor, mem: torch.Tensor, mem_pos: torch.Tensor,
                attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = self.norm_cross(q)
        x, _ = self.cross(x + q_pos, mem + mem_pos, mem, attn_mask=attn_mask, need_weights=False)
        q = q + self.drop(x)
        x = self.norm_self(q)
        x, _ = self.self_attn(x + q_pos, x + q_pos, x, need_weights=False)
        q = q + self.drop(x)
        q = q + self.drop(self.ffn(self.norm_ffn(q)))
        return q


class Mask2FormerLiteDecoder(nn.Module):
    """Mask2Former-style decoder returning per-pixel class logits ``[B, num_classes, H/4, W/4]`` (``produces_logits``:
    ``SegModel`` applies no 1x1 class head on top). ``channels[0]`` is the embedding width (256)."""

    produces_logits = True

    def __init__(self, embed_dim: Sequence[int], channels: Sequence[int], num_classes: int, *, num_queries: int = 32,
                 dec_layers: int = 3, heads: int = 8, ffn_dim: int = 1024, dropout: float = 0.0, eps: float = 1e-6) -> None:
        super().__init__()
        if len(embed_dim) != 4:
            raise ValueError("Mask2FormerLiteDecoder needs 4 encoder levels")
        if num_classes < 2 or num_queries < 1 or dec_layers < 1:
            raise ValueError("Mask2FormerLiteDecoder: num_classes >= 2, num_queries >= 1, dec_layers >= 1")
        dim = int(channels[0]) if channels else 256
        self.dim, self.num_classes, self.num_queries, self.eps = dim, int(num_classes), int(num_queries), float(eps)
        # pixel decoder (FPN)
        self.lateral = nn.ModuleList(nn.Conv2d(int(c), dim, kernel_size=1) for c in embed_dim)
        self.mask_features = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, padding=1), nn.GroupNorm(32, dim), nn.ReLU(inplace=True))
        self.level_embed = nn.Parameter(torch.zeros(3, dim))
        nn.init.normal_(self.level_embed)
        # transformer decoder
        self.query_feat = nn.Embedding(self.num_queries, dim)
        self.query_pos = nn.Embedding(self.num_queries, dim)
        self.layers = nn.ModuleList(_DecoderLayer(dim, heads, ffn_dim, dropout) for _ in range(dec_layers))
        self.heads = heads
        self.decoder_norm = nn.LayerNorm(dim)
        self.class_head = nn.Linear(dim, self.num_classes + 1)
        self.mask_embed = MLP(dim, dim, dim, 3)
        self.out_channels = self.num_classes

    # ---- pieces

    def pixel_decoder(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Mask features at stride 4 and the stride-32/16/8 memory maps (deepest first)."""
        p = self.lateral[3](feats[3])
        levels = [p]
        for i in (2, 1, 0):
            lat = self.lateral[i](feats[i])
            p = lat + (p if p.shape[-2:] == lat.shape[-2:] else F.interpolate(p, size=lat.shape[-2:], mode="nearest"))
            levels.append(p)
        mask_features = self.mask_features(levels[-1])
        return mask_features, levels[:3]   # strides 32, 16, 8

    def predict(self, q: torch.Tensor, mask_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.decoder_norm(q)
        cls = self.class_head(q)                                    # [B, Q, C + 1]
        emb = self.mask_embed(q)                                    # [B, Q, dim]
        masks = torch.einsum("bqd,bdhw->bqhw", emb, mask_features)  # [B, Q, H/4, W/4]
        return cls, masks

    def attention_mask(self, masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Boolean ``[B * heads, Q, h * w]`` mask, True = do not attend (sigmoid(mask) < 0.5); fully masked rows unmasked."""
        m = F.interpolate(masks, size=size, mode="bilinear", align_corners=False).flatten(2)   # [B, Q, hw]
        am = m.sigmoid() < 0.5
        am = am & ~am.all(dim=-1, keepdim=True)
        return am.repeat_interleave(self.heads, dim=0).detach()

    # ---- forward

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        mask_features, memory = self.pixel_decoder(feats)
        b = mask_features.shape[0]
        dtype = mask_features.dtype
        mems, poss, sizes = [], [], []
        for i, f in enumerate(memory):
            h, w = f.shape[-2:]
            sizes.append((h, w))
            mems.append(f.flatten(2).transpose(1, 2))                                                   # [B, hw, dim]
            pos = sine_position_embedding(h, w, self.dim, f.device, dtype) + self.level_embed[i].to(dtype)
            poss.append(pos[None].expand(b, -1, -1))
        q = self.query_feat.weight[None].expand(b, -1, -1).to(dtype)
        q_pos = self.query_pos.weight[None].expand(b, -1, -1).to(dtype)
        cls, masks = self.predict(q, mask_features)
        for i, layer in enumerate(self.layers):
            k = i % len(mems)
            q = layer(q, q_pos, mems[k], poss[k], self.attention_mask(masks, sizes[k]))
            cls, masks = self.predict(q, mask_features)
        # semantic inference: mixture of query masks weighted by the query class probabilities (no "no object")
        probs = cls.float().softmax(-1)[..., :-1]                   # [B, Q, C]
        seg = torch.einsum("bqc,bqhw->bchw", probs, masks.float().sigmoid())
        return torch.log(seg + self.eps).to(dtype)
