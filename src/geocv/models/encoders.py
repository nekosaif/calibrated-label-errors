"""Encoder construction from an ``EncoderSpec`` and conversion of its outputs to a 4-level NCHW pyramid.

Registries: ``timm`` (``timm.create_model`` with ``features_only``), ``terratorch``
(``BACKBONE_REGISTRY.build``) and ``toy`` (a small conv net for tests). The ``band_kwarg.style``
of the model YAML says how the dataset bands reach the constructor:

* ``none``       nothing (DINOv3: fixed RGB)
* ``in_chans``   ``in_chans=len(bands)`` (timm ResNet-50, toy)
* ``model_bands`` ``model_bands=[names]`` (DOFA wavelengths)
* ``terramind``  ``modalities=[mod], bands={mod: [names]}``
* ``prithvi``    ``bands=[names]`` with an optional ``rename`` map (HLSBands)

``encoder.pretrained_weights`` (resnet50_ssl4eo): the timm model is built with ``pretrained=False`` and
``in_chans=len(bands)``, then an external checkpoint (a torchgeo weight enum) is loaded strictly, with
the first conv assembled by ``select_first_conv``: input channel ``i`` gets the checkpoint's slice for
``input_adaptation.from_pretrained[i]``, or keeps its fresh Kaiming init when that entry is ``None``.
No channel is averaged, repeated or rescaled (timm's own in_chans adaptation is never used for it).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from typing import Any, Sequence

import torch
from torch import nn

from geocv.config import EncoderSpec, ModelConfig

log = logging.getLogger(__name__)

FEATURE_FORMATS = ("nchw", "tokens", "tokens_cls")
PYRAMIDS = ("learned", "none")


class ToyConvEncoder(nn.Module):
    """Four conv stages at strides 4/8/16/32 with channels width * (1, 2, 4, 8)."""

    def __init__(self, in_chans: int, width: int = 8) -> None:
        super().__init__()
        dims = [width, 2 * width, 4 * width, 8 * width]
        self.stem = nn.Sequential(nn.Conv2d(in_chans, dims[0], 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(dims[0], dims[0], 3, stride=2, padding=1), nn.GELU())
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dims[i], dims[i + 1], 3, stride=2, padding=1), nn.BatchNorm2d(dims[i + 1]), nn.GELU())
            for i in range(3)
        )
        self.embed_dims = dims

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        out = [x]
        for st in self.stages:
            x = st(x)
            out.append(x)
        return out


def _band_kwargs(spec: EncoderSpec, mcfg: ModelConfig) -> dict[str, Any]:
    style = str(spec.band_kwarg.get("style", "none"))
    names = list(mcfg.model_band_names)
    if style == "none":
        return {}
    if style == "in_chans":
        return {"in_chans": mcfg.in_chans}
    if style == "model_bands":
        return {"model_bands": names}
    if style == "terramind":
        by_ds = dict(spec.band_kwarg.get("modality_by_dataset") or {})
        mod = str(by_ds.get(mcfg.dataset_name, spec.band_kwarg.get("modality", "S2L2A")))
        return {"modalities": [mod], "bands": {mod: names}}
    if style == "prithvi":
        rename = dict(spec.band_kwarg.get("rename") or {})
        return {"bands": [str(rename.get(n, n)) for n in names]}
    raise ValueError(f"unknown band_kwarg.style {style!r}")


# Band names the terratorch DOFA wavelength table lacks, with their centre wavelength in micrometres. Without the entry
# terratorch raises KeyError inside the registry, which surfaces as "could not be instantiated from any source"
# (every DOFA job on SpaceNet 2 failed at start). YELLOW is the WorldView-3 band 585-625 nm.
EXTRA_DOFA_WAVELENGTHS = {"YELLOW": 0.605}


def _add_dofa_wavelengths() -> None:
    from terratorch.models.backbones import dofa_vit

    for name, wave in EXTRA_DOFA_WAVELENGTHS.items():
        dofa_vit.waves_list.setdefault(name, wave)


def build_raw_encoder(mcfg: ModelConfig) -> nn.Module:
    spec = mcfg.encoder
    pretrained = mcfg.init == "pretrained"
    kwargs = dict(spec.kwargs)
    kwargs.update(_band_kwargs(spec, mcfg))
    if spec.registry == "toy":
        return ToyConvEncoder(kwargs.get("in_chans", mcfg.in_chans), int(kwargs.get("width", 8)))
    if spec.registry == "timm":
        import timm

        if spec.pretrained_weights:
            model = timm.create_model(spec.id, pretrained=False, **kwargs)
            if pretrained:
                load_selected_pretrained(model, mcfg, load_external_state_dict(spec.pretrained_weights))
        else:
            model = timm.create_model(spec.id, pretrained=pretrained, **kwargs)
        if spec.contiguous_dwconv:
            make_dwconv_inputs_contiguous(model)
        return model
    if spec.registry == "terratorch":
        from terratorch.registry import BACKBONE_REGISTRY

        if spec.band_kwarg.get("style") == "model_bands":
            _add_dofa_wavelengths()

        if "pretrained" in kwargs:
            kwargs["pretrained"] = bool(kwargs["pretrained"]) and pretrained
        return BACKBONE_REGISTRY.build(spec.id, **kwargs)
    raise ValueError(f"unknown encoder registry {spec.registry!r}")


def _contiguous_input(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
    return (args[0].contiguous(),) + tuple(args[1:])


def make_dwconv_inputs_contiguous(model: nn.Module) -> int:
    """Give every depthwise/grouped ``nn.Conv2d`` a contiguous (NCHW) input; returns the number hooked.

    Same arithmetic, other memory layout. Needed for the timm ConvNeXt on the GB10 (cuDNN 9.24, cu130):
    its ``conv_dw`` input is the channels_last view LayerNorm2d returns, and under bf16 autocast cuDNN
    rejects it with CUDNN_STATUS_BAD_PARAM (the contiguous copy runs).
    """
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.groups > 1:
            m.register_forward_pre_hook(_contiguous_input)
            n += 1
    return n


def load_external_state_dict(pw: dict[str, Any]) -> dict[str, torch.Tensor]:
    """State dict of ``encoder.pretrained_weights`` (``source: torchgeo``, ``enum: ResNet50_Weights.X``).

    torchgeo fetches into ``$TORCH_HOME/hub/checkpoints`` (``~/hf/torch`` on the fleet) and reuses the
    cached file; ``sha256`` in the YAML, when given, is checked against that file.
    """
    source = str(pw.get("source", ""))
    if source != "torchgeo":
        raise ValueError(f"pretrained_weights.source {source!r} is not supported (only torchgeo)")
    import torchgeo.models as tgm

    cls_name, _, member = str(pw["enum"]).partition(".")
    weights = getattr(getattr(tgm, cls_name), member)
    sd = weights.get_state_dict(progress=False, check_hash=True)
    want = pw.get("sha256")
    if want:
        path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(weights.url))
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise ValueError(f"{path}: sha256 {h.hexdigest()} != pretrained_weights.sha256 {want}")
    return dict(sd)


def select_first_conv(pretrained_w: torch.Tensor, fresh_w: torch.Tensor, pretrained_bands: Sequence[str],
                      from_pretrained: Sequence[str | None]) -> torch.Tensor:
    """First-conv weight for the model's inputs: channel ``i`` = pretrained slice of ``from_pretrained[i]``
    (by name in ``pretrained_bands``), or ``fresh_w[:, i]`` (the model's own random init) when it is None."""
    if pretrained_w.shape[1] != len(pretrained_bands):
        raise ValueError(f"checkpoint first conv has {pretrained_w.shape[1]} input channels, "
                         f"pretrained_bands lists {len(pretrained_bands)}")
    if fresh_w.shape[1] != len(from_pretrained):
        raise ValueError(f"model first conv has {fresh_w.shape[1]} input channels, channel map has {len(from_pretrained)}")
    if pretrained_w.shape[0] != fresh_w.shape[0] or pretrained_w.shape[2:] != fresh_w.shape[2:]:
        raise ValueError(f"first conv shapes differ beyond the input channels: {tuple(pretrained_w.shape)} "
                         f"vs {tuple(fresh_w.shape)}")
    out = fresh_w.detach().clone().to(pretrained_w.dtype)
    for i, band in enumerate(from_pretrained):
        if band is not None:
            out[:, i] = pretrained_w[:, list(pretrained_bands).index(band)]
    return out


def load_selected_pretrained(model: nn.Module, mcfg: ModelConfig, state_dict: dict[str, torch.Tensor]) -> None:
    """Load ``state_dict`` strictly into ``model`` with the channel-selected first conv (see module doc)."""
    pw = mcfg.encoder.pretrained_weights or {}
    ia = mcfg.input_adaptation
    if not ia:
        raise ValueError(f"{mcfg.name}: pretrained_weights without an input_adaptation channel map")
    key = str(pw.get("first_conv", "conv1.weight"))
    sd = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
    own = model.state_dict()
    if key not in sd or key not in own:
        raise KeyError(f"first conv {key!r} missing from the checkpoint or the model")
    sd[key] = select_first_conv(sd[key], own[key], ia["pretrained_bands"], ia["from_pretrained"])
    model.load_state_dict(sd, strict=True)
    random_idx = [i for i, b in enumerate(ia["from_pretrained"]) if b is None]
    log.info("%s: loaded %s; first conv channels %s <- %s%s", mcfg.name, pw.get("enum"), mcfg.bands,
             ia["from_pretrained"], f" (random init: {[mcfg.bands[i] for i in random_idx]})" if random_idx else "")


def tokens_to_nchw(x: torch.Tensor, drop_leading: int = 0) -> torch.Tensor:
    """``(B, [cls +] H*W, D)`` -> ``(B, D, H, W)`` for a square token grid."""
    if x.dim() != 3:
        raise ValueError(f"expected token tensor (B, N, D), got {tuple(x.shape)}")
    if drop_leading:
        x = x[:, drop_leading:, :]
    b, n, d = x.shape
    h = int(math.isqrt(n))
    if h * h != n:
        raise ValueError(f"{n} tokens do not form a square grid (drop_leading={drop_leading})")
    return x.transpose(1, 2).reshape(b, d, h, h)


class EncoderPyramid(nn.Module):
    """Raw encoder -> list of 4 NCHW maps at strides 4/8/16/32 with channels ``self.channels``."""

    def __init__(self, raw: nn.Module, spec: EncoderSpec) -> None:
        super().__init__()
        if spec.feature_format not in FEATURE_FORMATS:
            raise ValueError(f"feature_format must be one of {FEATURE_FORMATS}")
        if spec.pyramid not in PYRAMIDS:
            raise ValueError(f"pyramid must be one of {PYRAMIDS}")
        self.raw, self.spec = raw, spec
        self.forward_fn = getattr(raw, spec.forward_method)
        dims = list(spec.embed_dims)
        if len(dims) != 4:
            raise ValueError("embed_dims must list exactly 4 levels (UNet decoder with 4 blocks)")
        if spec.pyramid == "learned":
            from terratorch.models.necks import LearnedInterpolateToPyramidal

            self.neck: nn.Module | None = LearnedInterpolateToPyramidal(dims)
            self.channels = list(self.neck.embedding_dim)
        else:
            self.neck = None
            self.channels = dims

    def backbone_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Raw encoder outputs as 4 NCHW maps at the encoder's native stride(s), before the neck."""
        feats = self.forward_fn(x)
        if isinstance(feats, torch.Tensor):
            feats = [feats]
        feats = list(feats)
        if self.spec.select_indices is not None:
            feats = [feats[i] for i in self.spec.select_indices]
        if self.spec.feature_format == "tokens":
            feats = [tokens_to_nchw(f) for f in feats]
        elif self.spec.feature_format == "tokens_cls":
            feats = [tokens_to_nchw(f, drop_leading=1) for f in feats]
        if len(feats) != 4:
            raise ValueError(f"encoder gave {len(feats)} feature levels, expected 4 (check out_indices / select_indices)")
        for f, d in zip(feats, self.spec.embed_dims):
            if f.shape[1] != d:
                raise ValueError(f"feature has {f.shape[1]} channels, embed_dims says {d}")
        return feats

    def apply_neck(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return feats if self.neck is None else self.neck(feats)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.apply_neck(self.backbone_features(x))


def build_encoder(mcfg: ModelConfig) -> EncoderPyramid:
    return EncoderPyramid(build_raw_encoder(mcfg), mcfg.encoder)


def find_vit(raw: nn.Module) -> nn.Module | None:
    """The module of a backbone that holds a ViT's ``patch_embed`` and its ``blocks`` (N20): the backbone itself
    or the first sub-module with both (timm ``features_only`` wraps the ViT in a FeatureGetterNet as ``.model``). None
    for a backbone without them (ResNet, ConvNeXt, the toy conv net)."""
    for m in raw.modules():
        blocks = getattr(m, "blocks", None)
        if isinstance(blocks, (nn.ModuleList, nn.Sequential)) and len(blocks) > 0 and isinstance(
                getattr(m, "patch_embed", None), nn.Module):
            return m
    return None


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def set_bn_eval(module: nn.Module) -> None:
    """Keep every normalisation layer with running statistics in eval mode (frozen encoder)."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
