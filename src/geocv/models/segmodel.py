"""Encoder + decoder + 1x1 head, with frozen-encoder support and partial freezing (N20, ``freeze_blocks``). A decoder
that returns the class logits itself (``produces_logits``: mask2former_lite, sam_lite) gets an identity head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from geocv.config import ModelConfig
from geocv.models.decoder import build_decoder
from geocv.models.encoders import EncoderPyramid, build_encoder, count_params, find_vit, set_bn_eval


class SegModel(nn.Module):
    def __init__(self, encoder: EncoderPyramid, decoder: nn.Module, num_classes: int, *, frozen_encoder: bool = False,
                 freeze_blocks: int | None = None) -> None:
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        if getattr(decoder, "produces_logits", False):
            if int(decoder.out_channels) != num_classes:
                raise ValueError(f"decoder returns {decoder.out_channels} class logits, the dataset has {num_classes} classes")
            self.head: nn.Module = nn.Identity()
        else:
            self.head = nn.Conv2d(int(decoder.out_channels), num_classes, kernel_size=1)
        self.num_classes = num_classes
        self.frozen_encoder = frozen_encoder
        self.freeze_blocks: int | None = None
        if frozen_encoder and freeze_blocks is not None:
            raise ValueError("frozen_encoder and freeze_blocks are two arms: set one of them")
        if frozen_encoder:
            self.freeze_encoder()
        if freeze_blocks is not None:
            self.freeze_first_blocks(freeze_blocks)

    def freeze_encoder(self) -> None:
        """No gradients for the encoder *backbone*; a learned pyramid neck stays trainable (it is decoder-side)."""
        self.frozen_encoder = True
        for p in self.encoder.raw.parameters():
            p.requires_grad_(False)
        set_bn_eval(self.encoder.raw)

    def freeze_first_blocks(self, k: int) -> None:
        """N20 partial freezing: no gradients for the patch embedding, the prefix tokens and the first ``k`` transformer
        blocks of a ViT backbone; blocks ``k..`` (and a final norm, where the backbone has one) are fine-tuned. The neck,
        the decoder and the head always train. ``k`` = 0 freezes the patch embedding and the tokens only; ``k`` = depth
        leaves no trainable block. Raises on a backbone without ``patch_embed`` and ``blocks`` (a CNN)."""
        vit = find_vit(self.encoder.raw)
        if vit is None:
            raise ValueError("freeze_blocks needs a ViT backbone (a module with patch_embed and blocks)")
        depth = len(vit.blocks)
        if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= depth:
            raise ValueError(f"freeze_blocks must be an integer in [0, {depth}] for this {depth}-block backbone, got {k!r}")
        for p in self.encoder.raw.parameters():
            p.requires_grad_(False)
        for m in self._trainable_backbone_modules(vit, k):
            for p in m.parameters():
                p.requires_grad_(True)
        self.freeze_blocks = k
        set_bn_eval(self.encoder.raw)
        self.train(self.training)

    @staticmethod
    def _trainable_backbone_modules(vit: nn.Module, k: int) -> list[nn.Module]:
        mods = list(vit.blocks[k:])
        for name in ("norm", "fc_norm"):      # after the last block; Identity (no parameters) in timm's DINOv3 feature nets
            m = getattr(vit, name, None)
            if isinstance(m, nn.Module):
                mods.append(m)
        return mods

    def encoder_freeze_info(self) -> dict[str, int | bool | None]:
        """What is trainable in the backbone, as realised (``requires_grad``), for the log, the manifest and the checks
        of geocv.run: depth and trainable blocks are None for a backbone that is not a ViT."""
        raw = self.encoder.raw
        vit = find_vit(raw)
        info: dict[str, int | bool | None] = {
            "frozen_encoder": bool(self.frozen_encoder), "freeze_blocks": self.freeze_blocks,
            "n_encoder_params": count_params(raw), "n_trainable_encoder_params": count_params(raw, trainable_only=True),
            "encoder_depth": None, "n_trainable_encoder_blocks": None,
        }
        if vit is not None:
            info["encoder_depth"] = len(vit.blocks)
            info["n_trainable_encoder_blocks"] = sum(
                1 for b in vit.blocks if any(p.requires_grad for p in b.parameters()))
        return info

    def train(self, mode: bool = True) -> "SegModel":
        super().train(mode)
        if self.frozen_encoder:
            self.encoder.raw.eval()  # eval-mode BN / dropout for the frozen backbone
        elif getattr(self, "freeze_blocks", None) is not None:
            # frozen part in eval mode (as a frozen backbone), the fine-tuned blocks in the mode asked for
            self.encoder.raw.eval()
            vit = find_vit(self.encoder.raw)
            for m in self._trainable_backbone_modules(vit, self.freeze_blocks):
                m.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if self.frozen_encoder:
            with torch.no_grad():
                feats = self.encoder.backbone_features(x)
        else:
            feats = self.encoder.backbone_features(x)
        y = self.head(self.decoder(self.encoder.apply_neck(feats)))
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y

    @property
    def n_params(self) -> int:
        return count_params(self)

    @property
    def n_trainable(self) -> int:
        return count_params(self, trainable_only=True)


def build_model(mcfg: ModelConfig, num_classes: int, *, freeze_blocks: int | None = None) -> SegModel:
    enc = build_encoder(mcfg)
    extra = {k: v for k, v in mcfg.decoder.items() if k not in ("impl", "channels")}
    dec = build_decoder(str(mcfg.decoder.get("impl", "terratorch_unet")), enc.channels,
                        [int(c) for c in mcfg.decoder.get("channels", [512, 256, 128, 64])], num_classes=num_classes, **extra)
    return SegModel(enc, dec, num_classes, frozen_encoder=mcfg.frozen_encoder, freeze_blocks=freeze_blocks)
