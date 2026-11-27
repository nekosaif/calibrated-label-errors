"""Four spatially structured label corruptions on a 2-D integer mask.

Contract shared by all generators (tested in ``tests/noise``):

* ignore pixels never move, are never created and never removed;
* the output has the dtype and shape of the input;
* the result is a deterministic function of ``(mask, knob, noise_seed, tile_id)``;
* all random draws are made before the knob is used, so for a fixed tile the
  effect is monotone in the knob (larger knob = superset of changes, or a
  strictly larger displacement).

Labels are only ever redistributed inside a tile: no generator introduces a
class value that is absent from the input tile.
"""

from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
from scipy import ndimage

from geocv.noise.rng import NOISE_TYPES, VARIANT_TYPES, NoiseType, fixed_direction, realise_knob, tile_rng

_EIGHT = np.ones((3, 3), dtype=bool)


def _check_mask(mask: np.ndarray) -> None:
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    if not np.issubdtype(mask.dtype, np.integer):
        raise TypeError(f"mask must have an integer dtype, got {mask.dtype}")


def _fill_from_nearest(values: np.ndarray, source_ok: np.ndarray) -> np.ndarray:
    """Replace every pixel where ``source_ok`` is False by the value of the nearest True pixel."""
    if source_ok.all():
        return values
    if not source_ok.any():
        raise ValueError("no source pixel to fill from")
    idx = ndimage.distance_transform_edt(~source_ok, return_distances=False, return_indices=True)
    return values[tuple(idx)]


# --------------------------------------------------------------------------- shift
def shift(mask: np.ndarray, knob: float, rng: np.random.Generator, ignore_index: int | None) -> np.ndarray:
    """Translate the whole label mask by ``knob`` px in a random direction.

    The border uncovered by the translation is filled with the nearest valid
    label (edge replication, then nearest-valid repair where an ignore pixel
    was replicated or translated into a labelled position).
    """
    _check_mask(mask)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    u = rng.random()
    k = realise_knob(knob, u)
    h, w = mask.shape
    k = min(k, max(h, w) - 1)
    dy = int(np.rint(k * np.sin(angle)))
    dx = int(np.rint(k * np.cos(angle)))
    dy = int(np.clip(dy, -(h - 1), h - 1))
    dx = int(np.clip(dx, -(w - 1), w - 1))
    if (dy == 0 and dx == 0) or h == 0 or w == 0:
        return mask.copy()

    ign = (mask == ignore_index) if ignore_index is not None else np.zeros(mask.shape, bool)
    if ign.all():
        return mask.copy()

    # out[y, x] = mask[y - dy, x - dx], with edge replication outside.
    padded = np.pad(mask, ((abs(dy), abs(dy)), (abs(dx), abs(dx))), mode="edge")
    y0 = abs(dy) - dy
    x0 = abs(dx) - dx
    shifted = padded[y0 : y0 + h, x0 : x0 + w]

    if ignore_index is not None:
        valid_src = shifted != ignore_index
        if not valid_src.any():
            # The translation only brought ignore pixels in: repair from the
            # original tile instead so that no labelled pixel becomes ignore.
            shifted = _fill_from_nearest(mask, ~ign)
        else:
            shifted = _fill_from_nearest(shifted, valid_src)
    out = np.where(ign, mask, shifted)
    return out.astype(mask.dtype, copy=False)


# --------------------------------------------------------------------------- coarse
def coarse(mask: np.ndarray, knob: float, rng: np.random.Generator, ignore_index: int | None) -> np.ndarray:
    """Majority label over ``k x k`` blocks (``k = floor(knob) + Bernoulli``).

    The block grid has a random offset per tile. Ignore pixels do not vote
    and keep their value. Ties are broken by a per-tile random class
    priority, so the result is deterministic given the seed.
    """
    _check_mask(mask)
    ign = (mask == ignore_index) if ignore_index is not None else np.zeros(mask.shape, bool)
    valid = ~ign
    # Compact code table of the classes present (so a FLAIR tile with ignore=255 votes over
    # 13 columns, not 256); depends on the clean mask only, never on the knob.
    present, codes = np.unique(mask[valid], return_inverse=True)
    n_labels = max(1, int(present.size))
    u = rng.random()
    off_y, off_x = int(rng.integers(0, 1 << 30)), int(rng.integers(0, 1 << 30))
    priority = rng.permutation(n_labels)  # higher value wins ties
    k = realise_knob(knob, u)
    if k < 1:
        raise ValueError(f"coarse knob must be >= 1 (k=1 is the identity), got {knob}")
    h, w = mask.shape
    if k == 1 or h == 0 or w == 0 or not valid.any():
        return mask.copy()
    k = min(k, max(h, w))
    off_y %= k
    off_x %= k

    by = (np.arange(h) + off_y) // k
    bx = (np.arange(w) + off_x) // k
    nby, nbx = int(by[-1]) + 1, int(bx[-1]) + 1
    block = (by[:, None] * nbx + bx[None, :]).astype(np.int64)
    n_blocks = nby * nbx

    flat_idx = block[valid] * n_labels + codes.astype(np.int64).ravel()
    counts = np.bincount(flat_idx, minlength=n_blocks * n_labels).reshape(n_blocks, n_labels)
    # Lexicographic argmax: count first, then random priority.
    score = counts * np.int64(n_labels) + priority[None, :].astype(np.int64)
    score[counts == 0] = -1
    majority = present[np.argmax(score, axis=1)]
    out = majority[block].astype(mask.dtype)
    out[ign] = mask[ign]
    return out


# --------------------------------------------------------------------------- boundary
def boundary(mask: np.ndarray, knob: float, rng: np.random.Generator, ignore_index: int | None) -> np.ndarray:
    """Dilate or erode one class by ``knob`` px (Euclidean).

    Binary masks (labels {0, 1} besides ignore) always act on the foreground
    class 1; multi-class masks act on a class chosen uniformly among the
    classes present in the tile. Dilation overwrites valid pixels within
    ``k`` px of the class; erosion replaces class pixels within ``k`` px of
    another valid class by that nearest label.
    """
    _check_mask(mask)
    u = rng.random()
    dilate = bool(rng.random() < 0.5)
    class_pick = rng.random()
    k = realise_knob(knob, u)

    ign = (mask == ignore_index) if ignore_index is not None else np.zeros(mask.shape, bool)
    valid = ~ign
    present = np.unique(mask[valid])
    if k == 0 or present.size < 2:
        # k == 0 is the identity; with a single class nothing can be dilated
        # (no other pixels to overwrite) or eroded (no other label to fill).
        return mask.copy()
    binary = bool(np.all(np.isin(present, (0, 1))))
    if binary:
        cls = 1
    else:
        cls = int(present[int(class_pick * present.size) % present.size])
    is_cls = mask == cls
    if not is_cls.any():
        return mask.copy()

    out = mask.copy()
    if dilate:
        dist = ndimage.distance_transform_edt(~is_cls)
        grow = valid & ~is_cls & (dist <= k)
        out[grow] = cls
    else:
        other_valid = valid & ~is_cls
        if not other_valid.any():
            return mask.copy()
        dist, idx = ndimage.distance_transform_edt(~other_valid, return_indices=True)
        shrink = is_cls & (dist <= k)
        out[shrink] = mask[tuple(idx)][shrink]
    return out


# --------------------------------------------------------------------------- omission
def _components(mask: np.ndarray, cls: int) -> tuple[np.ndarray, int]:
    lab, n = ndimage.label(mask == cls, structure=_EIGHT)
    return lab, int(n)


def _weighted_pick(present: np.ndarray, weights: np.ndarray, u: np.ndarray, n: int) -> np.ndarray:
    """``n`` classes without replacement, P(class) proportional to ``weights`` (Efraimidis-Spirakis keys)."""
    w = np.where(weights > 0, weights, np.nan)
    keys = np.where(np.isnan(w), -1.0, u ** (1.0 / w))
    order = np.lexsort((present, -keys))  # best key first; equal keys -> smaller class value
    chosen = order[: min(n, int(np.count_nonzero(weights > 0)))]
    return np.sort(present[chosen])


def omission(
    mask: np.ndarray,
    knob: float,
    rng: np.random.Generator,
    ignore_index: int | None,
    classes_per_tile: int = 1,
    class_weighting: str = "objects",
) -> np.ndarray:
    """Remove each connected object of the chosen class(es) with probability ``knob``.

    Removed objects are filled with the surrounding label (nearest kept valid
    pixel). Binary masks ({0, 1} besides ignore) act on the foreground class 1.
    Multi-class masks pick ``classes_per_tile`` classes per tile (0 = every
    present class) without replacement, with probability proportional to the
    class's number of 8-connected components (``class_weighting="objects"``),
    so what is missed are objects, not pixels; ``"pixels"`` weights by pixel
    count and ``"uniform"`` picks among present classes uniformly.
    ``classes_per_tile`` is the escalation for datasets where one class per
    tile cannot reach the L2 target even at p = 1 (every object of that class
    missed); the calibration table records the value used.
    A tile whose valid area would be removed entirely is left unchanged,
    because there is no surrounding label to fill it with.
    """
    _check_mask(mask)
    if not 0.0 <= knob <= 1.0:
        raise ValueError(f"omission knob is a probability, got {knob}")
    if class_weighting not in ("objects", "pixels", "uniform"):
        raise ValueError(f"class_weighting must be 'objects', 'pixels' or 'uniform', got {class_weighting!r}")
    if int(classes_per_tile) != classes_per_tile or classes_per_tile < 0:
        raise ValueError(f"classes_per_tile must be a non-negative integer (0 = all), got {classes_per_tile!r}")
    classes_per_tile = int(classes_per_tile)

    ign = (mask == ignore_index) if ignore_index is not None else np.zeros(mask.shape, bool)
    valid = ~ign
    present = np.unique(mask[valid])
    # All draws depend on the clean mask only, never on the knob (monotonicity).
    u_cls = rng.random(present.size)
    n_pre = 4096  # uniforms for up to this many objects in one draw; more fall back to a second draw
    u_pre = rng.random(n_pre)
    if present.size < 2:
        return mask.copy()
    binary = bool(np.all(np.isin(present, (0, 1))))
    if binary:
        chosen = np.array([1], dtype=present.dtype)
        comps = {1: _components(mask, 1)}
    else:
        comps = {int(c): _components(mask, int(c)) for c in present}
        if class_weighting == "objects":
            weights = np.array([comps[int(c)][1] for c in present], dtype=np.float64)
        elif class_weighting == "pixels":
            weights = np.array([np.count_nonzero(mask == c) for c in present], dtype=np.float64)
        else:
            weights = np.ones(present.size, dtype=np.float64)
        n_pick = present.size if classes_per_tile == 0 else classes_per_tile
        chosen = _weighted_pick(present, weights, u_cls, n_pick)

    # One object id space over the chosen classes, in class order, so the
    # per-object uniforms are assigned canonically.
    lab = np.zeros(mask.shape, dtype=np.int64)
    n = 0
    for c in chosen:
        lab_c, n_c = comps[int(c)]
        if n_c:
            lab[lab_c > 0] = lab_c[lab_c > 0] + n
            n += n_c
    if n == 0:
        return mask.copy()
    u = u_pre[:n] if n <= n_pre else np.concatenate([u_pre, rng.random(n - n_pre)])
    drop = np.zeros(n + 1, dtype=bool)
    drop[1:] = u < knob
    removed = drop[lab]
    if not removed.any():
        return mask.copy()
    keep_valid = valid & ~removed
    if not keep_valid.any():
        # Everything valid would go: keep the object that would be dropped last
        # (largest uniform) so the fill has a source and the knob stays monotone.
        drop[int(np.argmax(u)) + 1] = False
        removed = drop[lab]
        keep_valid = valid & ~removed
        if not removed.any():
            return mask.copy()
    filled = _fill_from_nearest(mask, keep_valid)
    out = np.where(removed, filled, mask).astype(mask.dtype, copy=False)
    out[ign] = mask[ign]
    return out


# --------------------------------------------------------------------------- variants (N18)
def _translate(mask: np.ndarray, k: int, angle: float, ignore_index: int | None) -> np.ndarray:
    """``mask`` moved by ``k`` px along ``angle``, with the border and ignore handling of ``shift`` (same steps)."""
    h, w = mask.shape
    k = min(k, max(h, w) - 1)
    dy = int(np.rint(k * np.sin(angle)))
    dx = int(np.rint(k * np.cos(angle)))
    dy = int(np.clip(dy, -(h - 1), h - 1))
    dx = int(np.clip(dx, -(w - 1), w - 1))
    if (dy == 0 and dx == 0) or h == 0 or w == 0:
        return mask.copy()
    ign = (mask == ignore_index) if ignore_index is not None else np.zeros(mask.shape, bool)
    if ign.all():
        return mask.copy()
    padded = np.pad(mask, ((abs(dy), abs(dy)), (abs(dx), abs(dx))), mode="edge")
    y0 = abs(dy) - dy
    x0 = abs(dx) - dx
    shifted = padded[y0 : y0 + h, x0 : x0 + w]
    if ignore_index is not None:
        valid_src = shifted != ignore_index
        if not valid_src.any():
            shifted = _fill_from_nearest(mask, ~ign)
        else:
            shifted = _fill_from_nearest(shifted, valid_src)
    out = np.where(ign, mask, shifted)
    return out.astype(mask.dtype, copy=False)


def shift_fixed(
    mask: np.ndarray, knob: float, rng: np.random.Generator, ignore_index: int | None, *, angle: float
) -> np.ndarray:
    """Translate the label mask by ``knob`` px in the direction ``angle``, the same for every tile of a realisation.

    The one-sided version of ``shift`` (a systematic registration offset instead of a random direction per tile).
    Only the integer realisation of the knob is drawn per tile; ``corrupt`` supplies ``angle`` from the noise seed
    (``rng.fixed_direction``).
    """
    _check_mask(mask)
    u = rng.random()
    k = realise_knob(knob, u)
    return _translate(mask, k, angle, ignore_index)


def boundary_dilate(mask: np.ndarray, knob: float, rng: np.random.Generator, ignore_index: int | None) -> np.ndarray:
    """Dilate one class by ``knob`` px (Euclidean): ``boundary`` without its erosion half (over-inclusive outlines).

    Class choice as in ``boundary``: the foreground class 1 of a binary mask, else a class drawn uniformly among the
    classes present in the tile.
    """
    _check_mask(mask)
    u = rng.random()
    class_pick = rng.random()
    k = realise_knob(knob, u)
    ign = (mask == ignore_index) if ignore_index is not None else np.zeros(mask.shape, bool)
    valid = ~ign
    present = np.unique(mask[valid])
    if k == 0 or present.size < 2:
        return mask.copy()
    binary = bool(np.all(np.isin(present, (0, 1))))
    cls = 1 if binary else int(present[int(class_pick * present.size) % present.size])
    is_cls = mask == cls
    if not is_cls.any():
        return mask.copy()
    out = mask.copy()
    dist = ndimage.distance_transform_edt(~is_cls)
    out[valid & ~is_cls & (dist <= k)] = cls
    return out


# --------------------------------------------------------------------------- dispatch
Generator = Callable[[np.ndarray, float, np.random.Generator, int | None], np.ndarray]
GENERATORS: dict[NoiseType, Generator] = {
    "shift": shift,
    "coarse": coarse,
    "boundary": boundary,
    "omission": omission,
}
assert tuple(GENERATORS) == NOISE_TYPES
# The N18 variants live in their own table: GENERATORS (and everything that iterates it) stays the four types.
VARIANT_GENERATORS: dict[NoiseType, Callable[..., np.ndarray]] = {
    "shift_fixed": shift_fixed,
    "boundary_dilate": boundary_dilate,
}
assert tuple(VARIANT_GENERATORS) == VARIANT_TYPES

KNOB_BOUNDS: dict[NoiseType, tuple[float, float]] = {
    # (identity value, default upper bound used by calibration; absolute px or probability)
    "shift": (0.0, 128.0),
    "coarse": (1.0, 256.0),   # burn_scars L2 needs >128 px blocks (calibration: 128 px -> 0.75)
    "boundary": (0.0, 64.0),
    "omission": (0.0, 1.0),
    "shift_fixed": (0.0, 128.0),       # N18 variants: the bounds of the type they are a version of
    "boundary_dilate": (0.0, 64.0),
}


def corrupt(
    mask: np.ndarray,
    noise_type: NoiseType,
    knob: float,
    *,
    tile_id: str,
    noise_seed: int,
    ignore_index: int | None,
    params: Mapping[str, object] | None = None,
) -> np.ndarray:
    """Apply one noise type to one tile with the deterministic per-tile stream.

    ``params`` are the generator's optional keyword arguments (today only
    omission has any: ``classes_per_tile``, ``class_weighting``); they are
    recorded in the mask header and so take part in ``mask_sha``.
    """
    rng = tile_rng(noise_seed, tile_id, noise_type)
    if noise_type in VARIANT_GENERATORS:
        extra = {"angle": fixed_direction(noise_seed)} if noise_type == "shift_fixed" else {}
        out = VARIANT_GENERATORS[noise_type](mask, knob, rng, ignore_index, **extra, **dict(params or {}))
    else:
        out = GENERATORS[noise_type](mask, knob, rng, ignore_index, **dict(params or {}))
    if out.shape != mask.shape or out.dtype != mask.dtype:  # pragma: no cover - contract guard
        raise RuntimeError(f"{noise_type} changed shape/dtype: {mask.shape}/{mask.dtype} -> {out.shape}/{out.dtype}")
    return out
