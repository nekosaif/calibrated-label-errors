"""Noisy-vs-clean agreement metrics: mIoU, flip rate, boundary mIoU.

All metrics exclude ignore pixels of the clean mask. Dataset-level values are
computed from confusion/band counts accumulated over tiles (not averaged per
tile), and mIoU averages per-class IoU over the classes that occur in either
mask (union > 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


def default_boundary_d(shape: tuple[int, ...], frac: float = 0.02) -> int:
    """Boundary band width: ``frac`` of the tile diagonal, at least 1 px."""
    h, w = shape[-2], shape[-1]
    return max(1, int(round(frac * float(np.hypot(h, w)))))


def confusion_matrix(
    clean: np.ndarray, noisy: np.ndarray, n_classes: int, ignore_index: int | None
) -> np.ndarray:
    if clean.shape != noisy.shape:
        raise ValueError(f"shape mismatch {clean.shape} vs {noisy.shape}")
    valid = np.ones(clean.shape, bool) if ignore_index is None else clean != ignore_index
    c = clean[valid].astype(np.int64)
    n = noisy[valid].astype(np.int64)
    if c.size and (c.max() >= n_classes or n.max() >= n_classes or c.min() < 0 or n.min() < 0):
        raise ValueError(f"labels outside [0, {n_classes}) found (ignore_index={ignore_index})")
    return np.bincount(c * n_classes + n, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def iou_from_confusion(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class IoU and a boolean 'present' (union > 0) vector."""
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    present = union > 0
    iou = np.full(cm.shape[0], np.nan)
    iou[present] = inter[present] / union[present]
    return iou, present


def miou_from_confusion(cm: np.ndarray) -> float:
    iou, present = iou_from_confusion(cm)
    return float(np.mean(iou[present])) if present.any() else float("nan")


def boundary_band(class_mask: np.ndarray, d: int) -> np.ndarray:
    """Pixels of ``class_mask`` within ``d`` px of its complement (image border counts)."""
    if not class_mask.any():
        return class_mask
    padded = np.pad(class_mask, 1, constant_values=False)
    dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    return class_mask & (dist <= d)


def boundary_counts(
    clean: np.ndarray, noisy: np.ndarray, n_classes: int, ignore_index: int | None, d: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class intersection and union of the boundary bands (Cheng et al. 2021, per class).

    Ignore pixels (of the clean mask) belong to no class, so the band of a
    class also includes its border with ignore regions.
    """
    valid = np.ones(clean.shape, bool) if ignore_index is None else clean != ignore_index
    inter = np.zeros(n_classes, np.int64)
    union = np.zeros(n_classes, np.int64)
    classes = np.union1d(np.unique(clean[valid]), np.unique(noisy[valid]))
    for c in classes:
        c = int(c)
        bc = boundary_band((clean == c) & valid, d)
        bn = boundary_band((noisy == c) & valid, d)
        inter[c] = int(np.count_nonzero(bc & bn))
        union[c] = int(np.count_nonzero(bc | bn))
    return inter, union


@dataclass
class AgreementStats:
    """Accumulator for noisy-vs-clean agreement over many tiles."""

    n_classes: int
    ignore_index: int | None
    boundary_d: int | None = None
    cm: np.ndarray = field(init=False)
    b_inter: np.ndarray = field(init=False)
    b_union: np.ndarray = field(init=False)
    changed: int = 0
    valid: int = 0
    n_tiles: int = 0

    def __post_init__(self) -> None:
        self.cm = np.zeros((self.n_classes, self.n_classes), np.int64)
        self.b_inter = np.zeros(self.n_classes, np.int64)
        self.b_union = np.zeros(self.n_classes, np.int64)

    def add(self, clean: np.ndarray, noisy: np.ndarray) -> None:
        self.cm += confusion_matrix(clean, noisy, self.n_classes, self.ignore_index)
        valid = np.ones(clean.shape, bool) if self.ignore_index is None else clean != self.ignore_index
        self.valid += int(np.count_nonzero(valid))
        self.changed += int(np.count_nonzero((clean != noisy) & valid))
        self.n_tiles += 1
        if self.boundary_d is not None:
            bi, bu = boundary_counts(clean, noisy, self.n_classes, self.ignore_index, self.boundary_d)
            self.b_inter += bi
            self.b_union += bu

    def merge(self, other: "AgreementStats") -> "AgreementStats":
        self.cm += other.cm
        self.b_inter += other.b_inter
        self.b_union += other.b_union
        self.changed += other.changed
        self.valid += other.valid
        self.n_tiles += other.n_tiles
        return self

    @property
    def miou(self) -> float:
        return miou_from_confusion(self.cm)

    @property
    def per_class_iou(self) -> dict[int, float]:
        iou, present = iou_from_confusion(self.cm)
        return {int(c): float(iou[c]) for c in np.flatnonzero(present)}

    @property
    def pixel_change_rate(self) -> float:
        return self.changed / self.valid if self.valid else float("nan")

    @property
    def boundary_miou(self) -> float:
        if self.boundary_d is None:
            raise ValueError("boundary_d was not set")
        present = self.b_union > 0
        if not present.any():
            return float("nan")
        return float(np.mean(self.b_inter[present] / self.b_union[present]))

    @property
    def boundary_miou_drop(self) -> float:
        """Drop of boundary mIoU against the clean mask (whose value is 1 by definition)."""
        return 1.0 - self.boundary_miou
