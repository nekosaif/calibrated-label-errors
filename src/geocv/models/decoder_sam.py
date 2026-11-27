"""``sam_lite``: a SAM-style mask decoder (Kirillov et al. 2023, Sec. 3 and App. A) for the later block N10.
Pure PyTorch, no new dependency.

Design (prompt-free semantic reduction of the SAM mask decoder):

* **Image embedding** -- SAM reads one 256-channel map at stride 16 from its image encoder. Here that map is the
  stride-16 level of the study's 4-level pyramid (the frozen-or-finetuned encoder's own feature, after the learned
  pyramid neck for the ViT models), projected to ``embed`` (256) channels by a 1x1 conv + LayerNorm2d (SAM's neck
  without the 3x3 conv). The stride-4/8/32 levels are not used.
* **Tokens** -- SAM's output tokens without any prompt: one learned IoU token plus ``num_classes`` learned mask
  tokens (one per class, as SAM's multi-mask output has one token per candidate mask). No sparse or dense prompt
  embedding enters, so the decoder is a fixed-query head. The IoU token takes part in every attention step as in
  SAM, but the IoU prediction head is omitted: there is no IoU target without a matching step.
* **Two-way transformer** -- ``depth`` (2) layers of SAM's TwoWayAttentionBlock: token self-attention, token-to-image
  cross-attention, token MLP, image-to-token cross-attention (cross-attention at ``embed / 2`` internal width, SAM's
  ``attention_downsample_rate`` 2), each with a residual and LayerNorm, then the final token-to-image attention.
  The image position encoding is the sinusoidal 2-D embedding (SAM's random Fourier features replaced by the
  deterministic DETR form; same role).
* **Upscaling** -- two transposed 2x2 stride-2 convolutions (``embed`` -> ``embed/4`` -> ``embed/8``) with LayerNorm2d
  and GELU between, stride 16 -> stride 4, as SAM's ``output_upscaling``.
* **Hypernetwork MLPs** -- one 3-layer MLP per class maps its mask token to ``embed/8`` weights; the mask logits are
  the dot product with the upscaled embedding, output ``[B, num_classes, H/4, W/4]``. These per-class mask logits
  are read directly as the per-pixel class logits of ``SegModel`` (``produces_logits``), so the harness's
  cross-entropy and mIoU path is unchanged.

Parameter count (embed 256, MLP 1024, depth 2) over a 1024-channel stride-16 map: about 2.6 M at 2 classes and
4.2 M at 13 classes (the hypernetwork MLPs are per class).
"""

from __future__ import annotations

import math

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from geocv.models.decoder_m2f import MLP, sine_position_embedding


class LayerNorm2d(nn.Module):
    """Channel LayerNorm on NCHW maps (SAM's ``LayerNorm2d``)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _Attention(nn.Module):
    """SAM's ``Attention``: q/k/v projections at an internal width ``dim // downsample``, multi-head dot product."""

    def __init__(self, dim: int, heads: int, downsample: int = 1) -> None:
        super().__init__()
        inner = dim // downsample
        if inner % heads:
            raise ValueError("attention width must divide by the number of heads")
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(dim, inner), nn.Linear(dim, inner), nn.Linear(dim, inner)
        self.out_proj = nn.Linear(inner, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b = q.shape[0]
        q, k, v = (p(x).reshape(b, x.shape[1], self.heads, -1).transpose(1, 2)
                   for p, x in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v)))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(b, -1, out.shape[1] * out.shape[-1]))


class TwoWayAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_dim: int, skip_first_pe: bool, sam_exact: bool = False) -> None:
        super().__init__()
        self.sam_exact = bool(sam_exact)   # N15: SAM's skip_first_layer_pe block has no self-attn residual
        self.self_attn = _Attention(dim, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_t2i = _Attention(dim, heads, downsample=2)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.ReLU(inplace=True), nn.Linear(mlp_dim, dim))
        self.norm3 = nn.LayerNorm(dim)
        self.cross_i2t = _Attention(dim, heads, downsample=2)
        self.norm4 = nn.LayerNorm(dim)
        self.skip_first_pe = skip_first_pe

    def forward(self, tokens: torch.Tensor, image: torch.Tensor, tok_pe: torch.Tensor,
                img_pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.skip_first_pe and self.sam_exact:
            tokens = self.norm1(self.self_attn(tokens, tokens, tokens))
        else:
            q = tokens if self.skip_first_pe else tokens + tok_pe
            tokens = self.norm1(tokens + self.self_attn(q, q, tokens))
        q, k = tokens + tok_pe, image + img_pe
        tokens = self.norm2(tokens + self.cross_t2i(q, k, image))
        tokens = self.norm3(tokens + self.mlp(tokens))
        q, k = tokens + tok_pe, image + img_pe
        image = self.norm4(image + self.cross_i2t(k, q, tokens))
        return tokens, image


class SAMLiteDecoder(nn.Module):
    """SAM-style mask decoder returning per-pixel class logits ``[B, num_classes, H/4, W/4]`` from the stride-16 map
    (``produces_logits``: ``SegModel`` applies no 1x1 class head). ``channels[0]`` is the embedding width (256)."""

    produces_logits = True

    def __init__(self, embed_dim: Sequence[int], channels: Sequence[int], num_classes: int, *, depth: int = 2,
                 heads: int = 8, mlp_dim: int = 1024, level: int = 2, sam_exact: bool = False) -> None:
        super().__init__()
        if len(embed_dim) != 4:
            raise ValueError("SAMLiteDecoder needs 4 encoder levels")
        if num_classes < 2 or depth < 1:
            raise ValueError("SAMLiteDecoder: num_classes >= 2, depth >= 1")
        dim = int(channels[0]) if channels else 256
        self.dim, self.num_classes, self.level = dim, int(num_classes), int(level)
        self.neck = nn.Sequential(nn.Conv2d(int(embed_dim[self.level]), dim, kernel_size=1, bias=False), LayerNorm2d(dim))
        self.iou_token = nn.Embedding(1, dim)
        self.mask_tokens = nn.Embedding(self.num_classes, dim)
        self.blocks = nn.ModuleList(TwoWayAttentionBlock(dim, heads, mlp_dim, skip_first_pe=(i == 0), sam_exact=sam_exact)
                                    for i in range(depth))
        self.final_attn = _Attention(dim, heads, downsample=2)
        self.norm_final = nn.LayerNorm(dim)
        self.upscale = nn.Sequential(nn.ConvTranspose2d(dim, dim // 4, kernel_size=2, stride=2), LayerNorm2d(dim // 4), nn.GELU(),
                                     nn.ConvTranspose2d(dim // 4, dim // 8, kernel_size=2, stride=2), nn.GELU())
        self.hypernets = nn.ModuleList(MLP(dim, dim, dim // 8, 3) for _ in range(self.num_classes))
        self.out_channels = self.num_classes
        # N15 sam_pretrained: the exact SAM mask-decoder forward so SAM's weights apply as trained: random
        # Fourier image PE (PositionEmbeddingRandom, matrix loaded from SAM) and the prompt-free dense embedding
        # (no_mask_embed) added to every image pixel. Off for sam_lite (N10), whose parameters and RNG stream stay as run.
        self.sam_exact = bool(sam_exact)
        if self.sam_exact:
            self.register_buffer("pe_gaussian", torch.randn(2, dim // 2))
            self.no_mask_embed = nn.Embedding(1, dim)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        image = self.neck(feats[self.level])                                 # [B, dim, h, w] at stride 16
        b, _, h, w = image.shape
        dtype = image.dtype
        if self.sam_exact:
            image = image + self.no_mask_embed.weight[0, :, None, None].to(dtype)
            img_pe = self._random_pe(h, w, image.device, dtype)[None].expand(b, -1, -1)
        else:
            img_pe = sine_position_embedding(h, w, self.dim, image.device, dtype)[None].expand(b, -1, -1)
        img = image.flatten(2).transpose(1, 2)                               # [B, hw, dim]
        tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)[None].expand(b, -1, -1).to(dtype)
        tok_pe = tokens
        for blk in self.blocks:
            tokens, img = blk(tokens, img, tok_pe, img_pe)
        tokens = self.norm_final(tokens + self.final_attn(tokens + tok_pe, img + img_pe, img))
        mask_tokens = tokens[:, 1:1 + self.num_classes]                      # drop the IoU token
        up = self.upscale(img.transpose(1, 2).reshape(b, self.dim, h, w))    # [B, dim/8, 4h, 4w]
        hyper = torch.stack([net(mask_tokens[:, i]) for i, net in enumerate(self.hypernets)], dim=1)   # [B, C, dim/8]
        return torch.einsum("bcd,bdhw->bchw", hyper, up)

    def reset_class_heads(self) -> None:
        """Re-initialise the per-class parts (mask tokens, hypernetwork MLPs) with PyTorch's default initialisation,
        as a from-scratch sam_lite head starts them (N15 class_init 'random')."""
        nn.init.normal_(self.mask_tokens.weight)
        for net in self.hypernets:
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    m.reset_parameters()

    def _random_pe(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """SAM's PositionEmbeddingRandom on the h x w grid, ``[h * w, dim]`` row-major (matches img.flatten(2))."""
        y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
        x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
        coords = torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1)    # [h, w, 2] as (x, y)
        coords = 2 * math.pi * ((2 * coords - 1) @ self.pe_gaussian.float())
        return torch.cat([coords.sin(), coords.cos()], dim=-1).reshape(h * w, self.dim).to(dtype)
