"""SAM ViT-B mask-decoder initialisation for ``sam_lite`` (decoder_sam.py): copies the pretrained SAM mask decoder
(Kirillov et al. 2023) into a ``SAMLiteDecoder`` so the N10 head can be run SAM-initialised instead of from scratch.

Weights: Hugging Face ``facebook/sam-vit-base`` (Apache-2.0, the HF port of ``sam_vit_b_01ec64.pth``) pinned at
``SAM_REVISION``; only ``model.safetensors`` is read, from the local hub cache (``$HF_HOME/hub``, ``~/hf/hub`` by
default as in ``run.configure_offline_hub``). Workers run with ``HF_HUB_OFFLINE=1``, so the cache must be filled once::

    HF_HOME=~/hf python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/sam-vit-base',
        revision='70c1a07f894ebb5b307fd9eaaee97b9dfc16068f', allow_patterns=['*.json', '*.safetensors'])"

Mapping (HF name, ``mask_decoder.`` prefix dropped -> sam_lite name; every listed tensor has ``weight`` and ``bias``):

==================================================================  ===========================================
``iou_token.weight``                                                 ``iou_token.weight``
``mask_tokens.weight`` row ``k mod 4``                               ``mask_tokens.weight`` row ``k``
``transformer.layers.{i}.self_attn.{q,k,v,out}_proj``                ``blocks.{i}.self_attn.{q,k,v,out}_proj``
``transformer.layers.{i}.cross_attn_token_to_image.*`` (width 128)   ``blocks.{i}.cross_t2i.*``
``transformer.layers.{i}.cross_attn_image_to_token.*`` (width 128)   ``blocks.{i}.cross_i2t.*``
``transformer.layers.{i}.layer_norm{1..4}``                          ``blocks.{i}.norm{1..4}``
``transformer.layers.{i}.mlp.lin1`` / ``mlp.lin2``                   ``blocks.{i}.mlp.0`` / ``mlp.2``
``transformer.final_attn_token_to_image.*``                          ``final_attn.*``
``transformer.layer_norm_final_attn``                                ``norm_final``
``upscale_conv1`` / ``upscale_layer_norm`` / ``upscale_conv2``       ``upscale.0`` / ``upscale.1`` / ``upscale.3``
``output_hypernetworks_mlps.{k mod 4}.{proj_in,layers.0,proj_out}``  ``hypernets.{k}.layers.{0,1,2}``
==================================================================  ===========================================

Mapped by group (one attention, norm, MLP, conv or hypernetwork MLP): a group loads only when every tensor in it has
SAM's exact shape; otherwise the whole group stays as initialised and is listed under ``mismatched`` (with a warning,
or a ``ValueError`` under ``strict``). Not mapped: the encoder-specific ``neck`` (1x1 conv into 256 channels +
LayerNorm2d), SAM's IoU prediction head (sam_lite has none), blocks beyond SAM's depth 2. SAM's image positional
encoding (``shared_image_embedding.positional_embedding`` = ``prompt_encoder.pe_layer.positional_encoding_gaussian_matrix``,
[2, 128]) and the prompt-free dense embedding (``prompt_encoder.no_mask_embed``) are loaded only into a decoder that
has a ``pe_gaussian`` buffer / ``no_mask_embed`` embedding (today's sam_lite has neither; see ``deviations`` in the
report for the exact decoder_sam.py change). ``neck_norm=True`` instead sets the neck LayerNorm2d to SAM's image-encoder
output norm (``vision_encoder.neck.layer_norm2``) with ``no_mask_embed`` folded into its bias, which reproduces SAM's
affine on the image embedding the mask decoder was trained on.

The loader reads no global RNG state, so it does not perturb the seeded initialisation of anything built after it.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn

SAM_REPO = "facebook/sam-vit-base"
SAM_REVISION = "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"
SAM_FILE = "model.safetensors"
SAM_FILE_SHA256 = "892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579"   # = the hub blob name

# The SAM ViT-B mask decoder (SamMaskDecoderConfig of the pinned revision; the original TwoWayTransformer defaults).
SAM_DIM, SAM_DEPTH, SAM_HEADS, SAM_MLP_DIM, SAM_DOWNSAMPLE, SAM_NUM_MASK_TOKENS = 256, 2, 8, 2048, 2, 4
SAM_LN_EPS, SAM_LN2D_EPS = 1e-5, 1e-6    # nn.LayerNorm default in the original transformer.py; LayerNorm2d 1e-6

_ATTN = (("self_attn", "self_attn"), ("cross_attn_token_to_image", "cross_t2i"), ("cross_attn_image_to_token", "cross_i2t"))
_PROJ = ("q_proj", "k_proj", "v_proj", "out_proj")
_WB = ("weight", "bias")
_PE_KEY = "shared_image_embedding.positional_embedding"
_NO_MASK_KEY = "prompt_encoder.no_mask_embed.weight"
_NECK_LN = "vision_encoder.neck.layer_norm2"
_READ_PREFIXES = ("mask_decoder.", _PE_KEY, _NO_MASK_KEY, _NECK_LN)

# What to change in decoder_sam.py when a group does not match SAM (keyed by the group kind).
_FIX = {
    "mlp": f"TwoWayAttentionBlock MLP width: SAMLiteDecoder(mlp_dim={SAM_MLP_DIM}) (decoder_sam.py default is 1024; "
           f"build_decoder forwards the key, e.g. DECODER_CFG {{'impl': 'sam_lite', ..., 'mlp_dim': {SAM_MLP_DIM}}})",
    "attn": f"_Attention widths: channels[0] = {SAM_DIM}, self-attention downsample 1, the three cross-attentions "
            f"downsample {SAM_DOWNSAMPLE} (internal width {SAM_DIM // SAM_DOWNSAMPLE})",
    "norm": f"LayerNorm width channels[0] = {SAM_DIM}",
    "upscale": f"upscale = ConvTranspose2d({SAM_DIM}, {SAM_DIM // 4}, 2, 2), LayerNorm2d({SAM_DIM // 4}), GELU, "
               f"ConvTranspose2d({SAM_DIM // 4}, {SAM_DIM // 8}, 2, 2), GELU",
    "hypernet": f"hypernets = MLP({SAM_DIM}, {SAM_DIM}, {SAM_DIM // 8}, 3) per class",
    "token": f"token width channels[0] = {SAM_DIM}",
    "pe": f"pe_gaussian buffer of shape [2, {SAM_DIM // 2}]",
    "no_mask": f"no_mask_embed = nn.Embedding(1, {SAM_DIM})",
}


class SAMWeightsNotCachedError(FileNotFoundError):
    """The pinned SAM checkpoint is not in the local Hugging Face cache (and downloading was not allowed)."""


def sam_cache_dir() -> Path:
    """The hub cache the workers use: ``$HF_HUB_CACHE``, else ``$HF_HOME/hub``, else ``~/hf/hub``."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", str(Path.home() / "hf"))) / "hub"


def sam_checkpoint_path(*, local_files_only: bool = True, cache_dir: str | Path | None = None) -> Path:
    """Path of the pinned ``model.safetensors`` in the hub cache; ``SAMWeightsNotCachedError`` when it is absent."""
    from huggingface_hub import hf_hub_download

    cache = Path(cache_dir) if cache_dir is not None else sam_cache_dir()
    try:
        return Path(hf_hub_download(SAM_REPO, SAM_FILE, revision=SAM_REVISION, cache_dir=str(cache),
                                    local_files_only=local_files_only))
    except Exception as e:  # LocalEntryNotFoundError, offline mode, network errors: all mean "not usable here"
        raise SAMWeightsNotCachedError(
            f"SAM weights {SAM_REPO}@{SAM_REVISION} ({SAM_FILE}) not found in the HF cache {cache} "
            f"(local_files_only={local_files_only}). Fill it once on a machine with network access: "
            f"HF_HOME={cache.parent} python -c \"from huggingface_hub import snapshot_download; "
            f"snapshot_download('{SAM_REPO}', revision='{SAM_REVISION}', allow_patterns=['*.json', '*.safetensors'])\""
        ) from e


def read_sam_tensors(*, local_files_only: bool = True, cache_dir: str | Path | None = None) -> dict[str, torch.Tensor]:
    """The SAM tensors the loader can use (mask decoder, image PE matrix, no-mask embedding, image-encoder output
    norm), float32 on CPU, read lazily from the safetensors file."""
    from safetensors import safe_open

    path = sam_checkpoint_path(local_files_only=local_files_only, cache_dir=cache_dir)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        out = {k: f.get_tensor(k) for k in f.keys() if k.startswith(_READ_PREFIXES)}
    if sum(k.startswith("mask_decoder.") for k in out) != 120 or _PE_KEY not in out or _NO_MASK_KEY not in out:
        raise ValueError(f"{path} is not the SAM ViT-B checkpoint this loader expects (mask-decoder tensors missing)")
    return out


def sam_decoder_mapping(decoder: nn.Module) -> list[tuple[str, str, list[tuple[str, str, list[int] | None]]]]:
    """``[(group, kind, [(sam_key, decoder_name, sam_rows), ...]), ...]``: the SAM source of every sam_lite tensor
    with a SAM counterpart. ``sam_rows`` selects rows of the SAM tensor (class ``k`` <- SAM mask token ``k mod 4``)."""
    nc = int(decoder.num_classes)
    groups: list[tuple[str, str, list[tuple[str, str, list[int] | None]]]] = [
        ("iou_token", "token", [("mask_decoder.iou_token.weight", "iou_token.weight", None)]),
        ("mask_tokens", "token", [("mask_decoder.mask_tokens.weight", "mask_tokens.weight",
                                   [k % SAM_NUM_MASK_TOKENS for k in range(nc)])]),
    ]
    for i in range(min(len(decoder.blocks), SAM_DEPTH)):
        s, d = f"mask_decoder.transformer.layers.{i}.", f"blocks.{i}."
        for sa, da in _ATTN:
            groups.append((d + da, "attn", [(f"{s}{sa}.{p}.{wb}", f"{d}{da}.{p}.{wb}", None) for p in _PROJ for wb in _WB]))
        for n in range(1, 5):
            groups.append((f"{d}norm{n}", "norm", [(f"{s}layer_norm{n}.{wb}", f"{d}norm{n}.{wb}", None) for wb in _WB]))
        groups.append((f"{d}mlp", "mlp", [(f"{s}mlp.{a}.{wb}", f"{d}mlp.{b}.{wb}", None)
                                          for a, b in (("lin1", 0), ("lin2", 2)) for wb in _WB]))
    t = "mask_decoder.transformer."
    groups.append(("final_attn", "attn", [(f"{t}final_attn_token_to_image.{p}.{wb}", f"final_attn.{p}.{wb}", None)
                                          for p in _PROJ for wb in _WB]))
    groups.append(("norm_final", "norm", [(f"{t}layer_norm_final_attn.{wb}", f"norm_final.{wb}", None) for wb in _WB]))
    for s, d in (("upscale_conv1", "upscale.0"), ("upscale_layer_norm", "upscale.1"), ("upscale_conv2", "upscale.3")):
        groups.append((d, "upscale", [(f"mask_decoder.{s}.{wb}", f"{d}.{wb}", None) for wb in _WB]))
    for k in range(nc):
        s = f"mask_decoder.output_hypernetworks_mlps.{k % SAM_NUM_MASK_TOKENS}."
        groups.append((f"hypernets.{k}", "hypernet", [(f"{s}{a}.{wb}", f"hypernets.{k}.layers.{j}.{wb}", None)
                                                      for j, a in enumerate(("proj_in", "layers.0", "proj_out"))
                                                      for wb in _WB]))
    if isinstance(getattr(decoder, "pe_gaussian", None), torch.Tensor):          # forward-compatible: SAM's image PE
        groups.append(("pe_gaussian", "pe", [(_PE_KEY, "pe_gaussian", None)]))
    if isinstance(getattr(decoder, "no_mask_embed", None), nn.Embedding):       # forward-compatible: dense no-mask prompt
        groups.append(("no_mask_embed", "no_mask", [(_NO_MASK_KEY, "no_mask_embed.weight", None)]))
    return groups


def _first_block_self_attn_residual(decoder: nn.Module) -> bool | None:
    """Probe block 0: True when its self-attention keeps a residual (``norm1(t + attn(t))``), False for SAM's
    ``skip_first_layer_pe`` form (``norm1(attn(t))``), None if neither. Uses a local generator only."""
    blk = decoder.blocks[0]
    p = next(blk.parameters())
    g = torch.Generator().manual_seed(0)
    tok = torch.randn(1, 3, decoder.dim, generator=g).to(p)
    img = torch.randn(1, 4, decoder.dim, generator=g).to(p)
    seen: list[torch.Tensor] = []
    hook = blk.norm1.register_forward_hook(lambda _m, args, _o: seen.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            blk(tok, img, tok, torch.zeros_like(img))
            attn = blk.self_attn(tok, tok, tok)
    finally:
        hook.remove()
    if not seen:
        return None
    if torch.allclose(seen[0], attn, atol=1e-5):
        return False
    if torch.allclose(seen[0], tok + attn, atol=1e-5):
        return True
    return None


def _deviations(decoder: nn.Module, neck_norm: bool) -> list[dict[str, str]]:
    """Forward-semantics differences from SAM that tensor shapes cannot reveal, each with the decoder_sam.py fix."""
    out: list[dict[str, str]] = []
    if len(decoder.blocks) != SAM_DEPTH:
        out.append({"what": "depth", "sam": str(SAM_DEPTH), "sam_lite": str(len(decoder.blocks)),
                    "fix": f"build sam_lite with depth={SAM_DEPTH}"})
    heads = sorted({int(m.heads) for m in decoder.modules() if hasattr(m, "heads") and hasattr(m, "q_proj")})
    if heads != [SAM_HEADS]:
        out.append({"what": "attention heads", "sam": str(SAM_HEADS), "sam_lite": str(heads),
                    "fix": f"build sam_lite with heads={SAM_HEADS}"})
    eps = sorted({float(m.eps) for m in decoder.modules() if isinstance(m, nn.LayerNorm)})
    if eps and eps != [SAM_LN_EPS]:
        out.append({"what": "transformer LayerNorm eps", "sam": str(SAM_LN_EPS), "sam_lite": str(eps),
                    "fix": f"nn.LayerNorm(dim, eps={SAM_LN_EPS})"})
    eps2d = sorted({float(m.eps) for m in decoder.modules() if type(m).__name__ == "LayerNorm2d"})
    if eps2d and eps2d != [SAM_LN2D_EPS]:
        out.append({"what": "LayerNorm2d eps", "sam": str(SAM_LN2D_EPS), "sam_lite": str(eps2d),
                    "fix": f"LayerNorm2d(c, eps={SAM_LN2D_EPS})"})
    if _first_block_self_attn_residual(decoder):
        out.append({"what": "first-block self-attention residual",
                    "sam": "skip_first_layer_pe block: queries = norm1(self_attn(q, q, q)), no residual",
                    "sam_lite": "tokens = norm1(tokens + self_attn(tokens, tokens, tokens))",
                    "fix": "TwoWayAttentionBlock.forward: if self.skip_first_pe: "
                           "tokens = self.norm1(self.self_attn(tokens, tokens, tokens)); else: q = tokens + tok_pe; "
                           "tokens = self.norm1(tokens + self.self_attn(q, q, tokens))"})
    if not isinstance(getattr(decoder, "pe_gaussian", None), torch.Tensor):
        out.append({"what": "image positional encoding",
                    "sam": "PositionEmbeddingRandom: c = ((j + 0.5) / w, (i + 0.5) / h), "
                           "pe = [sin, cos](2 pi (2c - 1) @ G), G = positional_encoding_gaussian_matrix [2, 128] "
                           "(fixed N(0, 1) buffer the pretrained q/k projections were trained against), 256 channels",
                    "sam_lite": "parameter-free DETR sine embedding (y half then x half, deterministic frequencies): "
                                "same width 256, different function, no tensor to load G into; left as is",
                    "fix": "SAMLiteDecoder.__init__: self.register_buffer('pe_gaussian', torch.randn(2, dim // 2)); "
                           "forward: replace sine_position_embedding by c = stack(meshgrid((arange(w) + .5) / w, "
                           "(arange(h) + .5) / h, indexing='xy'), -1).reshape(h * w, 2); "
                           "c = 2 * pi * ((2 * c - 1) @ self.pe_gaussian); img_pe = cat([c.sin(), c.cos()], -1) "
                           "(this loader then fills pe_gaussian from SAM)"})
    if not isinstance(getattr(decoder, "no_mask_embed", None), nn.Embedding) and not neck_norm:
        out.append({"what": "dense prompt embedding",
                    "sam": "without a mask prompt every image-embedding pixel gets + prompt_encoder.no_mask_embed",
                    "sam_lite": "no dense prompt term",
                    "fix": "SAMLiteDecoder: self.no_mask_embed = nn.Embedding(1, dim); forward: image = "
                           "self.neck(...) + self.no_mask_embed.weight[0, :, None, None] (or load with neck_norm=True, "
                           "which folds it into the neck LayerNorm2d bias)"})
    return out


def load_sam_decoder_weights(decoder: nn.Module, *, local_files_only: bool = True, cache_dir: str | Path | None = None,
                             strict: bool = False, neck_norm: bool = False) -> dict[str, Any]:
    """Copy the SAM ViT-B mask decoder into a ``sam_lite`` decoder (in place) and return a JSON-serialisable report:
    ``loaded`` {sam_lite name: SAM source}, ``left_random`` {sam_lite name: reason}, ``mismatched`` [shape mismatches,
    each with its decoder_sam.py fix], ``unused_sam`` {SAM name: reason}, ``deviations`` [forward differences shapes
    cannot show, each with its fix], and counts. ``strict`` raises on any shape mismatch before copying anything;
    ``neck_norm`` also sets the neck LayerNorm2d from SAM (see the module docstring)."""
    from geocv.models.decoder_sam import SAMLiteDecoder

    if not isinstance(decoder, SAMLiteDecoder):
        raise TypeError(f"load_sam_decoder_weights needs a sam_lite SAMLiteDecoder, got {type(decoder).__name__}")
    sam = read_sam_tensors(local_files_only=local_files_only, cache_dir=cache_dir)
    targets: dict[str, torch.Tensor] = {**dict(decoder.named_buffers()), **dict(decoder.named_parameters())}

    # Every group as [(decoder name, source tensor, source description, SAM keys read)].
    groups: list[tuple[str, str, list[tuple[str, torch.Tensor, str, tuple[str, ...]]]]] = [
        (group, kind, [(name, sam[key] if rows is None else sam[key][rows],
                        key if rows is None else f"{key}[k mod {SAM_NUM_MASK_TOKENS}]", (key,))
                       for key, name, rows in items])
        for group, kind, items in sam_decoder_mapping(decoder)]
    if neck_norm:   # SAM's image-embedding affine (+ the no-mask dense prompt unless the decoder has its own)
        fold = not isinstance(getattr(decoder, "no_mask_embed", None), nn.Embedding)
        bias = sam[f"{_NECK_LN}.bias"] + (sam[_NO_MASK_KEY][0] if fold else 0)
        groups.append(("neck.1", "norm", [
            ("neck.1.weight", sam[f"{_NECK_LN}.weight"], f"{_NECK_LN}.weight", (f"{_NECK_LN}.weight",)),
            ("neck.1.bias", bias, f"{_NECK_LN}.bias" + (f" + {_NO_MASK_KEY}[0]" if fold else ""),
             (f"{_NECK_LN}.bias",) + ((_NO_MASK_KEY,) if fold else ()))]))

    plan: list[tuple[str, torch.Tensor, str]] = []
    mismatched: list[dict[str, Any]] = []
    left: dict[str, str] = {}
    used: set[str] = set()
    bad_keys: set[str] = set()
    for group, kind, items in groups:
        bad = [(name, src, keys) for name, src, _, keys in items
               if name not in targets or tuple(targets[name].shape) != tuple(src.shape)]
        if not bad:
            plan.extend((name, src, desc) for name, src, desc, _ in items)
            used.update(k for *_, keys in items for k in keys)
            continue
        for name, src, keys in bad:
            mismatched.append({"group": group, "sam": keys[0], "sam_lite": name, "sam_shape": list(src.shape),
                               "sam_lite_shape": list(targets[name].shape) if name in targets else None,
                               "fix": _FIX[kind]})
        bad_keys.update(k for *_, keys in items for k in keys)
        left.update({name: f"shape mismatch with SAM in group {group} (whole group kept as initialised)"
                     for name, *_ in items if name in targets})
    if mismatched:
        msg = "; ".join(f"{m['sam_lite']} {m['sam_lite_shape']} vs SAM {m['sam']} {m['sam_shape']}" for m in mismatched)
        if strict:
            raise ValueError(f"sam_lite does not match the SAM mask decoder: {msg}")
        warnings.warn(f"SAM init: {len(mismatched)} tensors left as initialised (shape mismatch): {msg}", stacklevel=2)

    with torch.no_grad():
        for name, src, _ in plan:
            targets[name].copy_(src)
    loaded = {name: desc for name, _, desc in plan}
    for name in targets:
        if name in loaded or name in left:
            continue
        if name.startswith("neck."):
            left[name] = "encoder-specific projection into the 256-channel embedding (SAM's 768->256 neck belongs to its own ViT-B)"
        elif name.startswith("blocks."):
            left[name] = f"no SAM layer (SAM has {SAM_DEPTH} two-way blocks)"
        else:
            left[name] = "no SAM counterpart"
    unused: dict[str, str] = {}
    for key in sorted(sam):
        if key in used:
            continue
        if key in bad_keys:
            unused[key] = "shape mismatch with sam_lite (see mismatched)"
        elif ".iou_prediction_head." in key:
            unused[key] = "sam_lite omits the IoU prediction head (no IoU target without matching)"
        elif key == _PE_KEY:
            unused[key] = "sam_lite's image PE is the parameter-free sine embedding (see deviations)"
        elif key == _NO_MASK_KEY:
            unused[key] = "sam_lite has no dense prompt term (see deviations; neck_norm=True folds it into the neck)"
        elif key.startswith(_NECK_LN):
            unused[key] = "SAM image-encoder output norm; loaded into the neck LayerNorm2d only with neck_norm=True"
        elif ".mask_tokens." in key or ".output_hypernetworks_mlps." in key:
            unused[key] = "fewer than 4 classes: SAM mask tokens / hypernetwork MLPs >= num_classes unused"
        else:
            unused[key] = "SAM layer beyond the sam_lite depth"
    return {"repo": SAM_REPO, "revision": SAM_REVISION, "file": SAM_FILE, "num_classes": int(decoder.num_classes),
            "loaded": loaded, "left_random": left, "mismatched": mismatched, "unused_sam": unused,
            "deviations": _deviations(decoder, neck_norm),
            "n_loaded": len(loaded), "n_left_random": len(left), "n_mismatched": len(mismatched),
            "n_decoder_tensors": len(targets)}
