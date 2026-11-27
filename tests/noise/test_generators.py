"""Invariants of the four label-noise generators."""

from __future__ import annotations

import numpy as np
import pytest

from geocv.noise import NOISE_TYPES, corrupt, realise_knob, tile_rng
from geocv.noise.generators import boundary, coarse, omission, shift
from geocv.noise.metrics import AgreementStats

from noise_testlib import BURN_IGNORE, FLAIR_CLASSES, FLAIR_IGNORE

KNOBS = {
    "shift": [1.0, 3.5, 8.0],
    "coarse": [2.0, 4.5, 12.0],
    "boundary": [1.0, 2.5, 6.0],
    "omission": [0.2, 0.5, 0.9],
}
MONOTONE_KNOBS = {
    "shift": [0.0, 1.0, 2.0, 4.0, 8.0, 16.0],
    "coarse": [1.0, 2.0, 4.0, 8.0, 16.0],
    "boundary": [0.0, 1.0, 2.0, 4.0, 8.0, 16.0],
    "omission": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
}


def _cases(binary_tiles, multiclass_tiles):
    yield "binary", binary_tiles, BURN_IGNORE, 2
    yield "multi", multiclass_tiles, FLAIR_IGNORE, FLAIR_CLASSES


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_ignore_shape_dtype_invariants(noise_type, binary_tiles, multiclass_tiles):
    for _, tiles, ignore, n_classes in _cases(binary_tiles, multiclass_tiles):
        for knob in KNOBS[noise_type]:
            for tid, m in tiles.items():
                out = corrupt(m, noise_type, knob, tile_id=tid, noise_seed=1, ignore_index=ignore)
                assert out.shape == m.shape and out.dtype == m.dtype
                # ignore pixels never move, are never created and never removed
                assert np.array_equal(out == ignore, m == ignore), (noise_type, tid, knob)
                # labels are only redistributed: no new class appears in a tile
                assert set(np.unique(out)) <= set(np.unique(m))
                valid = m != ignore
                assert out[valid].max(initial=0) < n_classes


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_without_ignore_index(noise_type, multiclass_tiles):
    tid, m = next(iter(multiclass_tiles.items()))
    m = np.where(m == FLAIR_IGNORE, 0, m).astype(np.int32)
    out = corrupt(m, noise_type, KNOBS[noise_type][1], tile_id=tid, noise_seed=3, ignore_index=None)
    assert out.shape == m.shape and out.dtype == m.dtype
    assert set(np.unique(out)) <= set(np.unique(m))


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_determinism(noise_type, binary_tiles):
    tid, m = next(iter(binary_tiles.items()))
    knob = KNOBS[noise_type][1]
    a = corrupt(m, noise_type, knob, tile_id=tid, noise_seed=2, ignore_index=BURN_IGNORE)
    b = corrupt(m.copy(), noise_type, knob, tile_id=tid, noise_seed=2, ignore_index=BURN_IGNORE)
    assert np.array_equal(a, b)
    # different noise seed or tile id -> different stream (checked over the whole tile set)
    diff_seed = diff_tile = False
    for tid, m in binary_tiles.items():
        a = corrupt(m, noise_type, knob, tile_id=tid, noise_seed=2, ignore_index=BURN_IGNORE)
        c = corrupt(m, noise_type, knob, tile_id=tid, noise_seed=3, ignore_index=BURN_IGNORE)
        d = corrupt(m, noise_type, knob, tile_id=tid + "x", noise_seed=2, ignore_index=BURN_IGNORE)
        diff_seed |= not np.array_equal(a, c)
        diff_tile |= not np.array_equal(a, d)
    assert diff_seed and diff_tile


def test_tile_rng_is_independent_of_processing_order():
    r1 = tile_rng(1, "a", "shift").random(3)
    tile_rng(1, "b", "shift").random(5)
    r2 = tile_rng(1, "a", "shift").random(3)
    assert np.array_equal(r1, r2)
    assert not np.array_equal(r1, tile_rng(1, "a", "coarse").random(3))


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_knob_is_monotone(noise_type, binary_tiles, multiclass_tiles):
    for _, tiles, ignore, n_classes in _cases(binary_tiles, multiclass_tiles):
        mious, flips = [], []
        for knob in MONOTONE_KNOBS[noise_type]:
            st = AgreementStats(n_classes, ignore)
            for tid, m in tiles.items():
                st.add(m, corrupt(m, noise_type, knob, tile_id=tid, noise_seed=1, ignore_index=ignore))
            mious.append(st.miou)
            flips.append(st.pixel_change_rate)
        assert mious[0] == 1.0 and flips[0] == 0.0  # identity knob
        assert all(a >= b for a, b in zip(mious, mious[1:])), (noise_type, mious)
        assert all(a <= b for a, b in zip(flips, flips[1:])), (noise_type, flips)
        assert mious[-1] < 0.95


def test_omission_and_knob_realisation_are_monotone_per_tile(binary_tiles):
    """Random draws precede the knob, so a larger knob changes a superset of pixels."""
    for tid, m in binary_tiles.items():
        prev = None
        for p in [0.1, 0.3, 0.6, 0.9]:
            out = corrupt(m, "omission", p, tile_id=tid, noise_seed=7, ignore_index=BURN_IGNORE)
            changed = out != m
            if prev is not None:
                assert np.all(prev <= changed)
            prev = changed
        prev = None
        for k in [1.0, 2.0, 3.0, 5.0]:
            out = corrupt(m, "boundary", k, tile_id=tid, noise_seed=7, ignore_index=BURN_IGNORE)
            changed = out != m
            if prev is not None:
                assert np.all(prev <= changed)
            prev = changed


def test_realise_knob():
    assert realise_knob(3.0, 0.999) == 3
    assert realise_knob(3.25, 0.1) == 4
    assert realise_knob(3.25, 0.3) == 3
    assert realise_knob(0.0, 0.0) == 0
    with pytest.raises(ValueError):
        realise_knob(-1.0, 0.5)
    # expectation of the realised knob equals the real-valued knob
    us = np.random.default_rng(0).random(20000)
    assert abs(np.mean([realise_knob(2.3, u) for u in us]) - 2.3) < 0.02


def test_shift_fills_border_with_nearest_valid_label():
    m = np.zeros((20, 20), np.uint8)
    m[:, 10:] = 1
    m[0:3, :] = BURN_IGNORE
    out = shift(m, 5.0, np.random.default_rng(5), BURN_IGNORE)
    assert np.array_equal(out == BURN_IGNORE, m == BURN_IGNORE)
    assert (out != m).any()
    assert set(np.unique(out)) == {0, 1, BURN_IGNORE}
    # a translation by k px moves the vertical edge by about k px
    row = out[10]
    edge = int(np.argmax(row == 1))
    assert edge != 10 and abs(edge - 10) <= 6


def test_shift_zero_is_identity(binary_tiles):
    for tid, m in binary_tiles.items():
        assert np.array_equal(corrupt(m, "shift", 0.0, tile_id=tid, noise_seed=1, ignore_index=BURN_IGNORE), m)


def test_coarse_majority_and_tie_break():
    m = np.array([[0, 0, 1, 1], [0, 1, 1, 1], [BURN_IGNORE, BURN_IGNORE, 0, 1], [0, 0, 0, 1]], np.uint8)
    # k=2 with grid offset 0: blocks [[0,0],[0,1]] -> 0, [[1,1],[1,1]] -> 1, [[I,I],[0,0]] -> 0, [[0,1],[0,1]] tie
    outs = set()
    for seed in range(40):
        rng = np.random.default_rng(seed)
        out = coarse(m, 2.0, rng, BURN_IGNORE)
        assert np.array_equal(out == BURN_IGNORE, m == BURN_IGNORE)
        outs.add(out.tobytes())
    assert len(outs) > 1  # grid offset / tie-break vary with the seed
    # deterministic given the seed
    a = coarse(m, 2.0, np.random.default_rng(3), BURN_IGNORE)
    b = coarse(m, 2.0, np.random.default_rng(3), BURN_IGNORE)
    assert np.array_equal(a, b)
    assert np.array_equal(coarse(m, 1.0, np.random.default_rng(3), BURN_IGNORE), m)
    with pytest.raises(ValueError):
        coarse(m, 0.5, np.random.default_rng(0), BURN_IGNORE)


def test_coarse_blocks_are_constant_on_valid_pixels():
    m = (np.random.default_rng(0).random((32, 32)) < 0.5).astype(np.uint8)
    rng = np.random.default_rng(11)
    out = coarse(m, 8.0, rng, None)
    # recover the grid offset used by replaying the rng
    rng2 = np.random.default_rng(11)
    rng2.random()
    oy, ox = int(rng2.integers(0, 1 << 30)) % 8, int(rng2.integers(0, 1 << 30)) % 8
    by = (np.arange(32) + oy) // 8
    bx = (np.arange(32) + ox) // 8
    for i in np.unique(by):
        for j in np.unique(bx):
            blk = out[np.ix_(by == i, bx == j)]
            assert np.unique(blk).size == 1
            src = m[np.ix_(by == i, bx == j)]
            counts = np.bincount(src.ravel(), minlength=2)
            if counts[0] != counts[1]:
                assert blk.flat[0] == np.argmax(counts)


def test_boundary_binary_acts_on_foreground_only():
    m = np.zeros((40, 40), np.uint8)
    m[10:30, 10:30] = 1
    m[0, :] = BURN_IGNORE
    seen = set()
    for seed in range(10):
        out = boundary(m, 3.0, np.random.default_rng(seed), BURN_IGNORE)
        fg_before, fg_after = np.count_nonzero(m == 1), np.count_nonzero(out == 1)
        assert fg_after != fg_before
        seen.add("dilate" if fg_after > fg_before else "erode")
        changed = out != m
        # changes are within 3 px of the foreground contour
        yy, xx = np.nonzero(changed)
        assert np.all((yy >= 6) & (yy <= 33) & (xx >= 6) & (xx <= 33))
        assert np.all(((yy < 10) | (yy > 29) | (xx < 10) | (xx > 29)) | ((yy <= 13) | (yy >= 26) | (xx <= 13) | (xx >= 26)))
    assert seen == {"dilate", "erode"}


def test_boundary_multiclass_changes_one_class(multiclass_tiles):
    for tid, m in multiclass_tiles.items():
        out = corrupt(m, "boundary", 3.0, tile_id=tid, noise_seed=1, ignore_index=FLAIR_IGNORE)
        changed = out != m
        if not changed.any():
            continue
        before = np.unique(m[changed])
        after = np.unique(out[changed])
        # either one class grew (all changed pixels now carry it) or one class shrank
        assert after.size == 1 or before.size == 1


def test_omission_removes_whole_objects_and_fills_with_surrounding_label():
    m = np.zeros((40, 40), np.uint8)
    m[5:10, 5:10] = 1
    m[20:30, 20:30] = 1
    m[35:, :] = BURN_IGNORE
    out = omission(m, 1.0, np.random.default_rng(0), BURN_IGNORE)
    assert np.count_nonzero(out == 1) == 0
    assert np.array_equal(out == BURN_IGNORE, m == BURN_IGNORE)
    assert np.array_equal(omission(m, 0.0, np.random.default_rng(0), BURN_IGNORE), m)
    # each object is dropped as a whole
    from scipy import ndimage

    for p in [0.3, 0.5, 0.7]:
        out = omission(m, p, np.random.default_rng(1), BURN_IGNORE)
        lab, n = ndimage.label(m == 1, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            vals = np.unique(out[lab == i])
            assert vals.size == 1 and vals[0] in (0, 1)
    # a tile whose valid area is a single object cannot be filled: unchanged
    solid = np.ones((8, 8), np.uint8)
    assert np.array_equal(omission(solid, 1.0, np.random.default_rng(0), None), solid)


def test_omission_multiclass_fill_is_a_neighbouring_label(multiclass_tiles):
    for tid, m in multiclass_tiles.items():
        out = corrupt(m, "omission", 0.9, tile_id=tid, noise_seed=2, ignore_index=FLAIR_IGNORE)
        changed = out != m
        if not changed.any():
            continue
        removed_classes = np.unique(m[changed])
        assert removed_classes.size == 1  # one class per tile
        # filled labels are labels present elsewhere in the tile
        assert set(np.unique(out[changed])) <= set(np.unique(m[~changed]))


def test_all_ignore_tile_is_untouched():
    m = np.full((16, 16), BURN_IGNORE, np.uint8)
    for t in NOISE_TYPES:
        out = corrupt(m, t, 4.0 if t != "omission" else 0.5, tile_id="x", noise_seed=1, ignore_index=BURN_IGNORE)
        assert np.array_equal(out, m)


def test_bad_inputs():
    with pytest.raises(ValueError):
        corrupt(np.zeros((4, 4, 2), np.uint8), "shift", 1.0, tile_id="x", noise_seed=1, ignore_index=None)
    with pytest.raises(TypeError):
        corrupt(np.zeros((4, 4), np.float32), "shift", 1.0, tile_id="x", noise_seed=1, ignore_index=None)
    with pytest.raises(ValueError):
        corrupt(np.zeros((4, 4), np.uint8), "omission", 1.5, tile_id="x", noise_seed=1, ignore_index=None)
    with pytest.raises(ValueError):
        tile_rng(1, "x", "speckle")


def test_omission_classes_per_tile_escalation(multiclass_tiles):
    """More classes per tile = more missed objects; needed where one class cannot reach L2."""
    def miou(p, cpt):
        st = AgreementStats(FLAIR_CLASSES, FLAIR_IGNORE)
        for tid, m in multiclass_tiles.items():
            out = corrupt(m, "omission", p, tile_id=tid, noise_seed=1, ignore_index=FLAIR_IGNORE, params={"classes_per_tile": cpt})
            assert np.array_equal(out == FLAIR_IGNORE, m == FLAIR_IGNORE)
            assert set(np.unique(out)) <= set(np.unique(m))
            st.add(m, out)
        return st.miou

    at_one = [miou(1.0, cpt) for cpt in (1, 2, 3, 0)]
    assert all(a > b for a, b in zip(at_one, at_one[1:])), at_one
    # with every class a candidate the knob is still monotone and p=1 is not the identity
    all_cls = [miou(p, 0) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all_cls[0] == 1.0 and all(a >= b for a, b in zip(all_cls, all_cls[1:])), all_cls
    assert all_cls[-1] < 0.2
    # the classes dropped in a tile are at most classes_per_tile
    for tid, m in multiclass_tiles.items():
        out = corrupt(m, "omission", 1.0, tile_id=tid, noise_seed=1, ignore_index=FLAIR_IGNORE, params={"classes_per_tile": 2})
        changed = out != m
        assert np.unique(m[changed]).size <= 2
    with pytest.raises(ValueError):
        omission(next(iter(multiclass_tiles.values())), 0.5, np.random.default_rng(0), FLAIR_IGNORE, classes_per_tile=-1)
    with pytest.raises(ValueError):
        omission(next(iter(multiclass_tiles.values())), 0.5, np.random.default_rng(0), FLAIR_IGNORE, class_weighting="area")


def test_omission_keeps_one_object_when_everything_would_go():
    # two classes, each one object, every class a candidate: at p=1 one object must survive to fill from
    m = np.zeros((10, 10), np.uint8)
    m[:, 5:] = 1
    out = omission(m, 1.0, np.random.default_rng(0), None, classes_per_tile=0)
    assert np.unique(out).size == 1 and out.dtype == m.dtype
    assert np.array_equal(omission(m, 0.0, np.random.default_rng(0), None, classes_per_tile=0), m)


def test_omission_class_pick_is_object_weighted(multiclass_tiles):
    """Across seeds, the class with the most objects is picked most often (not the one with most pixels)."""
    from scipy import ndimage

    m = np.zeros((64, 64), np.uint8)  # class 0: one huge object; class 1: 12 small objects
    for i in range(3):
        for j in range(4):
            m[4 + 16 * i : 8 + 16 * i, 4 + 16 * j : 8 + 16 * j] = 1
    m[60:, 60:] = 2  # a third class so the mask is multi-class (one object)
    picks = {0: 0, 1: 0, 2: 0}
    for seed in range(60):
        out = omission(m, 1.0, np.random.default_rng(seed), None)
        changed = out != m
        if changed.any():
            picks[int(np.unique(m[changed])[0])] += 1
    assert picks[1] > picks[0] + picks[2]
    assert ndimage.label(m == 1, structure=np.ones((3, 3)))[1] == 12
