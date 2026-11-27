"""Per-layer diagnostics of block N20, the layer ablation.

No run keeps its checkpoint, so everything the layer ablation measures is computed here, inside the harness, at the end
of the run on the selected (best validation) weights, and written to ``metrics.json`` under the key ``layer_diag``
(``overrides.layer_diag: true``; off for every other job, whose files do not change). Three measurements:

  drift   relative weight drift from the pretrained initialisation per parameter group of the ViT backbone,
          ``||theta - theta0|| / ||theta0||`` (Frobenius over every parameter of the group): the patch embedding, the
          prefix tokens and other non-block parameters ("tokens"), and each transformer block. ``theta0`` is a CPU copy
          of the backbone's state taken right after the model is built (``snapshot``, about 1.2 GB for ViT-L in fp32).
  cka     linear CKA (Kornblith et al. 2019) between the fine-tuned and the pretrained backbone per layer (patch
          embedding and every block), on the crops of a fixed subset of clean test tiles: ``CKA_TILES`` tiles drawn with
          ``CKA_TILE_SEED`` (the same tiles for every run of a dataset, whatever the run's seed), each cut into the
          crop grid of the tiled inference; one sample per crop, the layer's output averaged over the patch tokens.
          The pretrained backbone is the same module with ``theta0`` loaded for the second pass (the fine-tuned weights
          are put back afterwards), in fp32 and eval mode.
  region  the clean-test confusion matrix split into the boundary band (valid pixels within ``d_px`` pixels, Chebyshev,
          of a valid pixel of another class in the clean test label; ``d_px`` is the Boundary-IoU distance,
          ``cfg.data.subsets.boundary_d_px``) and the interior (every other valid pixel). The two matrices add up
          to the run's test confusion matrix, so region mIoU, per-class IoU and error rates follow from them. Collected
          during the one test pass of ``geocv.train.evaluate`` (``RegionConfusion.update`` as its ``on_batch``).

``check_freeze`` is the harness assertion of the block: the trainable backbone parameters, as realised, are exactly the
ones the job asks for (``freeze_blocks``, ``frozen_encoder`` or neither). ``run_diagnostics`` also fails the run when a
frozen parameter group moved.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from geocv import metrics as M
from geocv.models.encoders import find_vit
from geocv.models.tiled import crop_offsets

VERSION = 1
CKA_TILES = 128          # clean test tiles of the CKA subset (all of them when the test split is smaller)
CKA_TILE_SEED = 0        # fixed: every run of a dataset uses the same tiles
CKA_BATCH = 32           # crops per forward pass
# Keys added to manifest.json for a job with freeze_blocks or layer_diag (after MANIFEST_KEYS; no other job gets them).
MANIFEST_KEYS = ("freeze_blocks", "frozen_encoder", "encoder_depth", "n_encoder_params", "n_trainable_encoder_params",
                 "n_trainable_encoder_blocks", "layer_diag")


# --------------------------------------------------------------------------- freezing check

def check_freeze(model: nn.Module, freeze_blocks: int | None, frozen_encoder: bool, *, need_vit: bool = False
                 ) -> dict[str, Any]:
    """``model.encoder_freeze_info`` after checking it against the job: raises RuntimeError when the realised set of
    trainable backbone parameters is not the one ``freeze_blocks`` / ``frozen_encoder`` ask for."""
    info = dict(model.encoder_freeze_info())
    raw = model.encoder.raw
    vit = find_vit(raw)
    if (need_vit or freeze_blocks is not None) and vit is None:
        raise RuntimeError("freeze_blocks / layer_diag need a ViT backbone (a module with patch_embed and blocks)")
    n_all, n_tr = int(info["n_encoder_params"]), int(info["n_trainable_encoder_params"])
    if freeze_blocks is not None:
        k, depth = int(freeze_blocks), len(vit.blocks)
        if getattr(model, "freeze_blocks", None) != k:
            raise RuntimeError(f"the job asks for freeze_blocks={k}, the model was built with {getattr(model, 'freeze_blocks', None)}")
        if not 0 <= k <= depth:
            raise RuntimeError(f"freeze_blocks={k} outside [0, {depth}]")
        frozen_ids = {id(p) for p in vit.patch_embed.parameters()} | {id(p) for b in vit.blocks[:k] for p in b.parameters()}
        tail_ids = {id(p) for b in vit.blocks[k:] for p in b.parameters()}
        bad_frozen = sum(p.numel() for p in raw.parameters() if id(p) in frozen_ids and p.requires_grad)
        bad_tail = sum(p.numel() for p in raw.parameters() if id(p) in tail_ids and not p.requires_grad)
        expected = sum(p.numel() for p in raw.parameters() if id(p) in tail_ids)
        for name in ("norm", "fc_norm"):
            m = getattr(vit, name, None)
            if isinstance(m, nn.Module):
                expected += sum(p.numel() for p in m.parameters() if id(p) not in tail_ids)
        if bad_frozen or bad_tail or n_tr != expected or info["n_trainable_encoder_blocks"] != depth - k:
            raise RuntimeError(
                f"partial freezing not realised: freeze_blocks={k} of {depth} blocks expects {expected} trainable "
                f"backbone parameters in {depth - k} blocks, the model has {n_tr} in {info['n_trainable_encoder_blocks']} "
                f"({bad_frozen} parameters trainable below block {k}, {bad_tail} frozen from block {k} on)")
    elif frozen_encoder:
        if n_tr != 0:
            raise RuntimeError(f"frozen_encoder: {n_tr} backbone parameters are trainable")
    elif n_tr != n_all:
        raise RuntimeError(f"fully trainable job: only {n_tr} of {n_all} backbone parameters are trainable")
    return info


# --------------------------------------------------------------------------- weight drift

def snapshot(raw: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copy of the backbone's state (parameters and buffers), the pretrained initialisation ``theta0``."""
    return {k: v.detach().to("cpu", copy=True) for k, v in raw.state_dict().items()}


def param_groups(raw: nn.Module) -> list[tuple[str, list[str]]]:
    """(group, parameter names) of a ViT backbone in forward order: patch_embed, tokens (every other parameter outside
    the blocks and the final norm: cls / register tokens, a position embedding), block_00 .. block_NN, and norm (the
    final norm, only where it has parameters)."""
    vit = find_vit(raw)
    if vit is None:
        raise RuntimeError("layer_diag needs a ViT backbone (a module with patch_embed and blocks)")
    owner: dict[int, str] = {}
    for p in vit.patch_embed.parameters():
        owner[id(p)] = "patch_embed"
    names = [f"block_{i:02d}" for i in range(len(vit.blocks))]
    for name, blk in zip(names, vit.blocks):
        for p in blk.parameters():
            owner[id(p)] = name
    for attr in ("norm", "fc_norm"):          # after the last block; trainable under freeze_blocks
        m = getattr(vit, attr, None)
        if isinstance(m, nn.Module):
            for p in m.parameters():
                owner.setdefault(id(p), "norm")
    groups: dict[str, list[str]] = {g: [] for g in ("patch_embed", "tokens", *names, "norm")}
    for pname, p in raw.named_parameters():
        groups[owner.get(id(p), "tokens")].append(pname)
    if not groups["norm"]:
        groups.pop("norm")
    return list(groups.items())


def weight_drift(raw: nn.Module, theta0: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Relative and absolute drift per parameter group, and for the whole backbone (``encoder_rel``)."""
    params = dict(raw.named_parameters())
    out: dict[str, Any] = {"groups": [], "rel": [], "abs": [], "norm0": [], "n_params": [], "trainable": []}
    tot_d = tot_0 = 0.0
    for group, names in param_groups(raw):
        d2 = n2 = 0.0
        n = 0
        for name in names:
            cur = params[name].detach().to("cpu", torch.float64)
            ref = theta0[name].to(torch.float64)
            d2 += float(((cur - ref) ** 2).sum())
            n2 += float((ref ** 2).sum())
            n += cur.numel()
        tot_d, tot_0 = tot_d + d2, tot_0 + n2
        out["groups"].append(group)
        out["abs"].append(float(np.sqrt(d2)))
        out["norm0"].append(float(np.sqrt(n2)))
        out["rel"].append(float(np.sqrt(d2 / n2)) if n2 > 0 else (0.0 if d2 == 0 else float("nan")))
        out["n_params"].append(int(n))
        out["trainable"].append(bool(names) and all(params[name].requires_grad for name in names))
    out["encoder_rel"] = float(np.sqrt(tot_d / tot_0)) if tot_0 > 0 else float("nan")
    return out


# --------------------------------------------------------------------------- linear CKA

def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA of two feature matrices (samples x features), columns centred: ||Y'X||_F^2 / (||X'X||_F ||Y'Y||_F).
    NaN when one of them is constant over the samples."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"linear_cka needs two (samples, features) matrices with the same samples, got {x.shape}, {y.shape}")
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    if x.shape[0] < x.shape[1]:      # Gram form, cheaper with fewer samples than features (same value)
        kx, ky = x @ x.T, y @ y.T
        num, den = float((kx * ky).sum()), float(np.linalg.norm(kx) * np.linalg.norm(ky))
    else:
        num = float(np.linalg.norm(y.T @ x) ** 2)
        den = float(np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))
    return num / den if den > 0 else float("nan")


def _pool(out: Any, n_prefix: int) -> torch.Tensor:
    """(B, D) mean of a layer output over its patch tokens: (B, N, D) tokens without the ``n_prefix`` leading ones, or
    (B, H, W, D) / (B, D) as they are."""
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = out.detach().float()
    if out.dim() == 3:
        return out[:, n_prefix:, :].mean(1)
    if out.dim() > 3:
        return out.flatten(1, -2).mean(1)
    return out


@torch.no_grad()
def layer_features(model: nn.Module, tiles: list[torch.Tensor], crop: int, n_axis: int, device: torch.device
                   ) -> tuple[list[str], list[np.ndarray | None]]:
    """(layer names, features per layer as (samples, D) float32 arrays; None for a layer the forward pass never ran):
    one sample per crop of the tiled-inference grid of every tile, pooled over the patch tokens."""
    raw = model.encoder.raw
    vit = find_vit(raw)
    if vit is None:
        raise RuntimeError("layer_diag needs a ViT backbone (a module with patch_embed and blocks)")
    n_prefix = int(getattr(vit, "num_prefix_tokens", 0) or 0)
    names = ["patch_embed"] + [f"block_{i:02d}" for i in range(len(vit.blocks))]
    store: dict[str, list[torch.Tensor]] = {n: [] for n in names}
    hooks = [vit.patch_embed.register_forward_hook(lambda _m, _i, o: store["patch_embed"].append(_pool(o, 0).cpu()))]
    for name, blk in zip(names[1:], vit.blocks):
        hooks.append(blk.register_forward_hook(lambda _m, _i, o, name=name: store[name].append(_pool(o, n_prefix).cpu())))
    was_training = model.training
    model.eval()
    try:
        batch: list[torch.Tensor] = []

        def flush() -> None:
            if batch:
                model.encoder.backbone_features(torch.stack(batch).to(device))
                batch.clear()

        for img in tiles:
            h, w = img.shape[-2:]
            ys = [0] if h == crop else crop_offsets(h, crop, n_axis)
            xs = [0] if w == crop else crop_offsets(w, crop, n_axis)
            for y0 in ys:
                for x0 in xs:
                    batch.append(img[..., y0:y0 + crop, x0:x0 + crop])
                    if len(batch) >= CKA_BATCH:
                        flush()
        flush()
    finally:
        for h_ in hooks:
            h_.remove()
        model.train(was_training)
    return names, [torch.cat(store[n]).numpy() if store[n] else None for n in names]


def cka_tile_positions(n_test: int, n_tiles: int = CKA_TILES, seed: int = CKA_TILE_SEED) -> list[int]:
    """Sorted positions (in the test split's order) of the CKA tiles: all of them when the split has at most ``n_tiles``."""
    if n_test <= n_tiles:
        return list(range(n_test))
    return sorted(int(i) for i in np.random.default_rng(seed).choice(n_test, size=n_tiles, replace=False))


def cka_vs_pretrained(model: nn.Module, theta0: dict[str, torch.Tensor], tiles: list[torch.Tensor], crop: int,
                      n_axis: int, device: torch.device) -> dict[str, Any]:
    """Linear CKA per layer between the model's backbone and the same backbone with ``theta0`` loaded. The fine-tuned
    weights are restored before returning (also when the reference pass fails)."""
    raw = model.encoder.raw
    names, tuned = layer_features(model, tiles, crop, n_axis, device)
    current = {k: v.detach().clone() for k, v in raw.state_dict().items()}
    try:
        raw.load_state_dict(theta0)
        _names, ref = layer_features(model, tiles, crop, n_axis, device)
    finally:
        raw.load_state_dict(current)
    del current
    values = [None if a is None or b is None else linear_cka(a, b) for a, b in zip(tuned, ref)]
    first = next((a for a in tuned if a is not None), None)
    return {"layers": names, "linear_cka": values, "n_samples": 0 if first is None else int(first.shape[0]),
            "dim": 0 if first is None else int(first.shape[1])}


# --------------------------------------------------------------------------- boundary band and interior

def label_boundary_band(target: Any, ignore_index: int | None, d_px: int) -> np.ndarray:
    """Boolean [N, H, W] mask of the boundary band of label maps: valid pixels with a valid pixel of another class
    within ``d_px`` pixels (Chebyshev distance, the 3x3 kernel applied ``d_px`` times of geocv.metrics Boundary IoU).
    Ignore pixels are never in the band and never make a boundary; the tile edge is not a boundary."""
    if d_px < 1:
        raise ValueError("d_px must be >= 1")
    t = M._label_array(target)
    valid = np.ones_like(t, dtype=bool) if ignore_index is None else t != ignore_index
    hi = np.where(valid, t, np.iinfo(np.int64).min)
    lo = np.where(valid, t, np.iinfo(np.int64).max)
    size = (1, 2 * d_px + 1, 2 * d_px + 1)
    mx = ndimage.maximum_filter(hi, size=size, mode="nearest")
    mn = ndimage.minimum_filter(lo, size=size, mode="nearest")
    return valid & (mx != mn)


class RegionConfusion:
    """Clean-test confusion matrices (rows target, columns prediction) of the boundary band and of the interior."""

    def __init__(self, num_classes: int, ignore_index: int | None, d_px: int) -> None:
        self.C, self.ignore, self.d_px = int(num_classes), ignore_index, int(d_px)
        self.band = np.zeros((self.C, self.C), np.int64)
        self.interior = np.zeros((self.C, self.C), np.int64)
        self.wall_s = 0.0

    def update(self, pred: Any, target: Any) -> None:
        t0 = time.time()
        p, t = M._label_array(pred), M._label_array(target)
        valid = np.ones_like(t, dtype=bool) if self.ignore is None else t != self.ignore
        band = label_boundary_band(t, self.ignore, self.d_px)
        inner = valid & ~band
        self.band += np.asarray(M.confusion_matrix(p[band], t[band], self.C, None))
        self.interior += np.asarray(M.confusion_matrix(p[inner], t[inner], self.C, None))
        self.wall_s += time.time() - t0

    @staticmethod
    def _region(cm: np.ndarray) -> dict[str, Any]:
        n = int(cm.sum())
        return {"confusion_matrix": cm.tolist(), "n_pixels": n, "miou": M.miou(cm),
                "per_class_iou": [float(v) for v in M.per_class_iou(cm)],
                "error_rate": float(1.0 - np.trace(cm) / n) if n else float("nan")}

    def result(self) -> dict[str, Any]:
        n_b, n_i = int(self.band.sum()), int(self.interior.sum())
        return {"d_px": self.d_px, "band": self._region(self.band), "interior": self._region(self.interior),
                "band_fraction": float(n_b / (n_b + n_i)) if n_b + n_i else float("nan")}


# --------------------------------------------------------------------------- the end-of-run entry

def run_diagnostics(model: nn.Module, theta0: dict[str, torch.Tensor], dm: Any, cfg: Any, device: torch.device,
                    region: RegionConfusion, test_confusion: Any, freeze_info: dict[str, Any],
                    log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """The ``layer_diag`` value of metrics.json. ``dm`` is the data module after ``setup('test')``, ``region`` the
    accumulator the test pass filled, ``test_confusion`` the run's test confusion matrix (the two regions must add up
    to it). Raises RuntimeError when a frozen parameter group moved or the regions do not add up."""
    log = log or (lambda _s: None)
    t_all = time.time()
    raw = model.encoder.raw

    t0 = time.time()
    drift = weight_drift(raw, theta0)
    moved = [g for g, a, tr in zip(drift["groups"], drift["abs"], drift["trainable"]) if not tr and a != 0.0]
    if moved:
        raise RuntimeError(f"frozen parameter groups changed during training: {moved}")
    t_drift = time.time() - t0

    total = np.asarray(test_confusion, dtype=np.int64)
    if not np.array_equal(region.band + region.interior, total):
        raise RuntimeError("layer_diag: band + interior confusion matrices differ from the test confusion matrix")

    t0 = time.time()
    from geocv.data.datamodule import TileDataset

    pos = cka_tile_positions(len(dm.test_idx))
    idx = [dm.test_idx[i] for i in pos]
    ds = TileDataset(dm.test_tiles, idx, normaliser=dm.norm, noisy=None, target="clean", mode="eval",
                     crop_size=cfg.data.crop_size)
    items = [ds[i] for i in range(len(ds))]
    tiles = [it["image"] for it in items]
    ids = [str(it["tile_id"]) for it in items]
    cka = cka_vs_pretrained(model, theta0, tiles, cfg.data.crop_size, cfg.data.n_tiles_per_axis, device)
    cka.update(n_tiles=len(tiles), crops_per_tile=(cka["n_samples"] // len(tiles)) if tiles else 0,
               tile_seed=CKA_TILE_SEED, tile_ids_sha1=hashlib.sha1("\n".join(ids).encode()).hexdigest(),
               pooling="mean over patch tokens", precision="32-true")
    t_cka = time.time() - t0

    peak = float(torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else 0.0
    out = {
        "version": VERSION,
        "encoder": {k: freeze_info.get(k) for k in MANIFEST_KEYS if k != "layer_diag"},
        "drift": drift, "cka": cka, "region": region.result(),
        "wall_s": {"drift": round(t_drift, 2), "cka": round(t_cka, 2), "region": round(region.wall_s, 2),
                   "total": round(time.time() - t_all + region.wall_s, 2)},
        "peak_mem_gb_with_diag": round(peak, 4),
    }
    log(f"layer_diag: drift {t_drift:.1f} s, cka {t_cka:.1f} s on {cka['n_samples']} crops of {len(tiles)} tiles, "
        f"region split {region.wall_s:.1f} s; encoder drift {drift['encoder_rel']:.4g}, band fraction "
        f"{out['region']['band_fraction']:.3f}")
    return out

