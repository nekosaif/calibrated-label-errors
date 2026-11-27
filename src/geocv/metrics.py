"""Segmentation metrics for the GeoCV label-noise study.

Every function accepts ``torch.Tensor`` or ``numpy.ndarray`` inputs and works on CPU
without CUDA. ``torch`` is optional at import time: with numpy inputs nothing here
needs it. Conventions:

* Confusion matrices have rows = target class and columns = predicted class.
* Pixels whose *target* equals ``ignore_index`` are excluded everywhere. Predictions
  at those pixels are never looked at.
* mIoU values are fractions in [0, 1]. The drop helpers convert to points (x100).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

try:  # torch is optional: numpy inputs never touch it
    import torch
except ImportError:  # pragma: no cover - exercised only in torch-less environments
    torch = None  # type: ignore[assignment]

POINTS = 100.0


def _is_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _np(x: Any) -> np.ndarray:
    if _is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _check_range(name: str, values: Any, num_classes: int) -> None:
    if values.numel() if _is_tensor(values) else values.size:
        lo, hi = int(values.min()), int(values.max())
        if lo < 0 or hi >= num_classes:
            raise ValueError(f"{name} has class ids in [{lo}, {hi}], expected [0, {num_classes - 1}]"
                             " (plus ignore_index for targets)")


def confusion_matrix(pred: Any, target: Any, num_classes: int, ignore_index: int | None = None):
    """Confusion matrix [C, C] (rows = target, cols = pred) over one batch.

    Returns an int64 ``torch.LongTensor`` (on the input device) if either input is a
    tensor, otherwise an int64 ``ndarray``. Sum matrices from several batches to
    accumulate over a dataset.
    """
    if _is_tensor(pred) or _is_tensor(target):
        ref = pred if _is_tensor(pred) else target
        p = torch.as_tensor(pred, device=ref.device).reshape(-1).long()
        t = torch.as_tensor(target, device=ref.device).reshape(-1).long()
        if p.shape != t.shape:
            raise ValueError(f"pred and target differ in size: {tuple(p.shape)} vs {tuple(t.shape)}")
        if ignore_index is not None:
            keep = t != ignore_index
            p, t = p[keep], t[keep]
        _check_range("pred", p, num_classes)
        _check_range("target", t, num_classes)
        return torch.bincount(t * num_classes + p, minlength=num_classes**2).reshape(num_classes, num_classes)
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    t = np.asarray(target).reshape(-1).astype(np.int64)
    if p.shape != t.shape:
        raise ValueError(f"pred and target differ in size: {p.shape} vs {t.shape}")
    if ignore_index is not None:
        keep = t != ignore_index
        p, t = p[keep], t[keep]
    _check_range("pred", p, num_classes)
    _check_range("target", t, num_classes)
    return np.bincount(t * num_classes + p, minlength=num_classes**2).reshape(num_classes, num_classes).astype(np.int64)


def per_class_iou(cm: Any) -> np.ndarray:
    """IoU per class from a confusion matrix; NaN for classes absent from target and pred."""
    c = _np(cm).astype(np.float64)
    tp = np.diag(c)
    union = c.sum(0) + c.sum(1) - tp
    out = np.full(len(tp), np.nan)
    present = union > 0
    out[present] = tp[present] / union[present]
    return out


def miou(cm: Any) -> float:
    """Mean IoU over the classes present in the target OR the prediction.

    A class with no target pixels and no predicted pixels (empty union) is dropped from
    the mean instead of counting as 0 or 1. A class that is predicted but absent from the
    target scores 0 and *is* counted (it is a false-positive class). This is the choice
    attributed to GeoBench-2 / torchmetrics' macro Jaccard; verify against the installed
    torchmetrics version before quoting the equivalence. Returns NaN for an empty matrix.
    """
    iou = per_class_iou(cm)
    return float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan")


def per_class_dict(cm: Any) -> dict[int, float]:
    """Per-class IoU as {class_id: iou}, omitting classes with empty union (JSON-safe)."""
    return {i: float(v) for i, v in enumerate(per_class_iou(cm)) if not math.isnan(v)}


# --------------------------------------------------------------------------- boundary IoU

def boundary_d_px(w_l2_px: float) -> int:
    """C21: d_px = max(3, w_L2), w_L2 = L2 boundary-noise displacement width in pixels."""
    return max(3, int(math.ceil(w_l2_px)))


def boundary_d_diagonal(height: int, width: int, ratio: float = 0.02) -> int:
    """Cheng et al. default band width: ``ratio`` of the image diagonal, rounded, at least 1."""
    return max(1, int(round(ratio * math.hypot(height, width))))


def _label_array(x: Any) -> np.ndarray:
    a = _np(x)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3:
        raise ValueError(f"expected [H, W] or [N, H, W] label maps, got shape {a.shape}")
    return a.astype(np.int64, copy=False)


def _boundary_band(mask: np.ndarray, ignore: np.ndarray, d_px: int, border_is_boundary: bool) -> np.ndarray:
    """Pixels of ``mask`` within Chebyshev distance d_px of the mask contour.

    Same construction as the official Boundary IoU code: ``mask - erode(mask)`` with a
    3x3 kernel applied d_px times. Ignore pixels are filled as foreground before the
    erosion so that they never create a contour, and are never part of the band.
    """
    fill = mask | ignore
    eroded = ndimage.binary_erosion(
        fill, structure=np.ones((1, 3, 3), dtype=bool), iterations=d_px,
        border_value=0 if border_is_boundary else 1,
    )
    return mask & ~eroded


def boundary_counts(pred: Any, target: Any, num_classes: int, ignore_index: int | None, d_px: int,
                    border_is_boundary: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-class (intersection, union) pixel counts of the boundary bands.

    Counts are summable over batches (dataset-level Boundary IoU, matching how the
    confusion matrix is accumulated). ``border_is_boundary=True`` treats the tile edge as
    background, as the official implementation does; False lets objects continue past it.
    """
    if d_px < 1:
        raise ValueError("d_px must be >= 1")
    p, t = _label_array(pred), _label_array(target)
    if p.shape != t.shape:
        raise ValueError(f"pred and target differ in shape: {p.shape} vs {t.shape}")
    ignore = (t == ignore_index) if ignore_index is not None else np.zeros_like(t, dtype=bool)
    inter = np.zeros(num_classes, dtype=np.int64)
    union = np.zeros(num_classes, dtype=np.int64)
    for c in range(num_classes):
        if c == ignore_index:
            continue
        g = t == c
        q = (p == c) & ~ignore
        if not (g.any() or q.any()):
            continue
        gb = _boundary_band(g, ignore, d_px, border_is_boundary)
        qb = _boundary_band(q, ignore, d_px, border_is_boundary)
        inter[c] = np.count_nonzero(gb & qb)
        union[c] = np.count_nonzero(gb | qb)
    return inter, union


def boundary_iou_from_counts(inter: Any, union: Any) -> tuple[np.ndarray, float]:
    """(per-class Boundary IoU with NaN where the union is empty, mean over present classes)."""
    i, u = _np(inter).astype(np.float64), _np(union).astype(np.float64)
    per = np.full(len(u), np.nan)
    ok = u > 0
    per[ok] = i[ok] / u[ok]
    return per, (float(np.nanmean(per)) if ok.any() else float("nan"))


def boundary_iou(pred: Any, target: Any, num_classes: int, ignore_index: int | None, d_px: int,
                 border_is_boundary: bool = True) -> tuple[np.ndarray, float]:
    """Boundary IoU (Cheng et al. 2021, CVPR) per class and mean over present classes.

    For class c, G_d / P_d are the target / predicted mask pixels within d_px (Chebyshev,
    3x3 kernel eroded d_px times) of their own contour; IoU = |G_d & P_d| / |G_d | P_d|,
    accumulated over all images passed in. A class is "present" when its band union is
    non-empty. If d_px exceeds the object's half-width the band is the whole object and
    the score equals the ordinary IoU for that object.
    """
    return boundary_iou_from_counts(*boundary_counts(pred, target, num_classes, ignore_index, d_px,
                                                     border_is_boundary))


# ----------------------------------------------------------------------- memorisation rate

def memorisation_counts(pred: Any, noisy_target: Any, clean_target: Any, num_classes: int,
                        ignore_index: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(hits[C], total[C]) over pixels where noisy != clean, indexed by the clean class.

    ``hits`` counts the pixels predicted as the noisy label. Pixels that are ignore in
    either target are excluded (ignore pixels never move, so they agree in both).
    """
    p, n, c = _np(pred).reshape(-1), _np(noisy_target).reshape(-1), _np(clean_target).reshape(-1)
    if not (p.shape == n.shape == c.shape):
        raise ValueError("pred, noisy_target and clean_target must have the same size")
    diff = n != c
    if ignore_index is not None:
        diff &= (n != ignore_index) & (c != ignore_index)
    _check_range("clean_target", c[diff], num_classes)
    cc = c[diff].astype(np.int64)
    hit = (p[diff] == n[diff])
    total = np.bincount(cc, minlength=num_classes).astype(np.int64)
    hits = np.bincount(cc[hit], minlength=num_classes).astype(np.int64)
    return hits, total


def memorisation_from_counts(hits: Any, total: Any) -> tuple[float, dict[int, float]]:
    """(overall rate, {clean class: rate}); classes without differing pixels are omitted."""
    h, t = _np(hits), _np(total)
    overall = float(h.sum() / t.sum()) if t.sum() > 0 else float("nan")
    return overall, {int(i): float(h[i] / t[i]) for i in np.flatnonzero(t > 0)}


def memorisation_rate(pred: Any, noisy_target: Any, clean_target: Any, ignore_index: int | None = None,
                      num_classes: int | None = None) -> tuple[float, dict[int, float]]:
    """Fraction of label-corrupted pixels (noisy != clean) predicted as the *noisy* label.

    Returns ``(overall, per_class)`` with per_class keyed by the clean class of the
    corrupted pixels. Overall is NaN when no pixel differs. ``num_classes`` defaults to
    1 + the largest label seen.
    """
    if num_classes is None:
        num_classes = int(max(_np(noisy_target).max(), _np(clean_target).max(), _np(pred).max())) + 1
    return memorisation_from_counts(*memorisation_counts(pred, noisy_target, clean_target, num_classes, ignore_index))


# --------------------------------------------------------------------- drop and retention

def paired_drop(clean: Any, cond: Any) -> np.ndarray:
    """Primary estimand: paired drop in mIoU *points*, (clean - cond) x 100, per seed.

    Inputs are mIoU fractions, aligned by seed (training seed = noise realisation).
    """
    return (np.asarray(clean, dtype=np.float64) - np.asarray(cond, dtype=np.float64)) * POINTS


def retention(clean: Any, cond: Any) -> np.ndarray:
    """Per-seed retention cond / clean (NaN where clean is 0)."""
    c = np.asarray(clean, dtype=np.float64)
    out = np.full(c.shape, np.nan)
    ok = c != 0
    out[ok] = np.asarray(cond, dtype=np.float64)[ok] / c[ok]
    return out


def mean_retention(clean: Any, cond: Any) -> float:
    """C28: retention is the mean of per-seed ratios, not the ratio of means."""
    return float(np.nanmean(retention(clean, cond)))
