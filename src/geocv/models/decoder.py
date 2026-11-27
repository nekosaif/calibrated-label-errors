"""Decoders over a 4-level pyramid: TerraTorch's ``UNetDecoder`` (the GB-2 recipe), a light test UNet, a
SegFormer-style all-MLP head (Xie et al. 2021) for the second-decoder re-grid (N7), and the two query-based heads of
the later blocks N9 / N10: ``mask2former_lite`` (decoder_m2f.py, Cheng et al. 2022, semantic reduction) and
``sam_lite`` (decoder_sam.py, Kirillov et al. 2023, prompt-free). The query-based heads return per-pixel class
logits themselves (``produces_logits``), so ``build_decoder`` needs ``num_classes`` for them and ``SegModel`` adds no
1x1 class head on top."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

DECODER_IMPLS = ("terratorch_unet", "simple_unet", "segformer_mlp", "mask2former_lite", "sam_lite", "mask2former_full",
                 "sam_pretrained")
# Decoders whose output already is the per-pixel class logits (no SegModel head); they take num_classes.
LOGIT_DECODERS = ("mask2former_lite", "sam_lite", "mask2former_full", "sam_pretrained")


class SimpleUNetDecoder(nn.Module):
    """Minimal UNet decoder (deepest level up, concat skip, two 3x3 convs); for the toy model only."""

    def __init__(self, embed_dim: Sequence[int], channels: Sequence[int]) -> None:
        super().__init__()
        if len(embed_dim) != 4 or len(channels) != 4:
            raise ValueError("SimpleUNetDecoder needs 4 encoder levels and 4 decoder widths")
        self.blocks = nn.ModuleList()
        in_ch = embed_dim[3]
        skips = [embed_dim[2], embed_dim[1], embed_dim[0], 0]
        for skip, out in zip(skips, channels):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(in_ch + skip, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(inplace=True),
                nn.Conv2d(out, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(inplace=True)))
            in_ch = out
        self.out_channels = channels[-1]

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = feats[3]
        skips = [feats[2], feats[1], feats[0], None]
        for block, skip in zip(self.blocks, skips):
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
            x = block(x)
        return x


class SegFormerMLPDecoder(nn.Module):
    """SegFormer all-MLP decode head (Xie et al. 2021, Sec. 3.2): each pyramid level is projected to ``embed``
    channels by a 1x1 conv (an MLP over channels), bilinearly upsampled to the stride-4 level, concatenated, and
    fused by a 1x1 conv + BN + ReLU. ``out_channels`` is ``embed``; the 1x1 class head lives in ``SegModel``.
    ``channels`` keeps the UNet decoder's call signature: its first entry is the embedding width, the rest is ignored."""

    def __init__(self, embed_dim: Sequence[int], channels: Sequence[int], dropout: float = 0.1) -> None:
        super().__init__()
        if len(embed_dim) != 4:
            raise ValueError("SegFormerMLPDecoder needs 4 encoder levels")
        embed = int(channels[0]) if channels else 256
        self.proj = nn.ModuleList(nn.Conv2d(int(c), embed, kernel_size=1) for c in embed_dim)
        self.fuse = nn.Sequential(nn.Conv2d(4 * embed, embed, kernel_size=1, bias=False),
                                  nn.BatchNorm2d(embed), nn.ReLU(inplace=True))
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.out_channels = embed

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        size = feats[0].shape[-2:]
        ups = [proj(f) if f.shape[-2:] == size else
               F.interpolate(proj(f), size=size, mode="bilinear", align_corners=False)
               for proj, f in zip(self.proj, feats)]
        return self.drop(self.fuse(torch.cat(ups, dim=1)))


def build_decoder(impl: str, embed_dim: Sequence[int], channels: Sequence[int], num_classes: int | None = None,
                  **kwargs: Any) -> nn.Module:
    """``kwargs`` are the model-YAML / override decoder config entries beyond ``impl`` and ``channels`` (N9: num_queries,
    dec_layers, heads; N10: depth, heads); the UNet and SegFormer heads accept none."""
    if impl in LOGIT_DECODERS and num_classes is None:
        raise ValueError(f"decoder {impl!r} needs num_classes (it returns the class logits itself)")
    if impl not in LOGIT_DECODERS and kwargs:
        raise ValueError(f"decoder {impl!r} takes no extra config keys, got {sorted(kwargs)}")
    if impl == "mask2former_lite":
        from geocv.models.decoder_m2f import Mask2FormerLiteDecoder

        return Mask2FormerLiteDecoder(embed_dim, channels, int(num_classes), **kwargs)
    if impl == "mask2former_full":   # N11: Hungarian matching set loss + deep supervision (decoder_m2f_full.py)
        from geocv.models.decoder_m2f_full import Mask2FormerFullDecoder

        return Mask2FormerFullDecoder(embed_dim, channels, int(num_classes), **kwargs)
    if impl == "sam_lite":
        from geocv.models.decoder_sam import SAMLiteDecoder

        return SAMLiteDecoder(embed_dim, channels, int(num_classes), **kwargs)
    if impl == "sam_pretrained":   # N15: the SAM-exact head initialised from the SAM ViT-B mask decoder
        from geocv.models.decoder_sam import SAMLiteDecoder
        from geocv.models.sam_weights import load_sam_decoder_weights

        # neck_norm: start the neck's LayerNorm2d at SAM's image-encoder output norm, so the new 1x1 projection feeds
        # the pretrained decoder embeddings with SAM's statistics; class_init "random": the per-class mask tokens and
        # hypernetwork MLPs start fresh (SAM has 4 mask tokens, so k mod 4 copies would start classes identical).
        neck_norm = bool(kwargs.pop("neck_norm", False))
        class_init = str(kwargs.pop("class_init", "sam"))
        dec = SAMLiteDecoder(embed_dim, channels, int(num_classes), sam_exact=True, **kwargs)
        rep = load_sam_decoder_weights(dec, local_files_only=True, strict=True, neck_norm=neck_norm)
        if rep.get("deviations"):
            raise ValueError(f"sam_pretrained still deviates from SAM: {rep['deviations']}")
        if class_init == "random":
            dec.reset_class_heads()
        elif class_init != "sam":
            raise ValueError(f"class_init must be 'sam' or 'random', got {class_init!r}")
        return dec
    if impl == "terratorch_unet":
        from terratorch.models.decoders.unet_decoder import UNetDecoder

        return UNetDecoder(list(embed_dim), list(channels))
    if impl == "simple_unet":
        return SimpleUNetDecoder(embed_dim, channels)
    if impl == "segformer_mlp":
        return SegFormerMLPDecoder(embed_dim, channels)
    raise ValueError(f"decoder impl must be one of {DECODER_IMPLS}, got {impl!r}")
