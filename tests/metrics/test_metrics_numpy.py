"""Hand-computed toy cases for geocv.metrics (numpy path)."""
import math

import numpy as np
import pytest

from geocv import metrics as M

IGN = 255


def _a(rows):
    return np.array(rows, dtype=np.int64)


# 3x3 toy: target classes 0,0,1 / 0,1,1 / 2,2,2
T3 = _a([[0, 0, 1], [0, 1, 1], [2, 2, 2]])
P3 = _a([[0, 1, 1], [0, 1, 2], [2, 2, 2]])
CM3 = _a([[2, 1, 0], [0, 2, 1], [0, 0, 3]])  # rows = target, cols = pred


def test_confusion_matrix_3x3():
    assert (M.confusion_matrix(P3, T3, 3) == CM3).all()
    assert M.confusion_matrix(P3, T3, 3).dtype == np.int64


def test_confusion_matrix_ignore_and_accumulation():
    t = T3.copy()
    t[0, 2] = IGN  # removes the (target 1, pred 1) pair
    cm = M.confusion_matrix(P3, t, 3, IGN)
    assert (cm == _a([[2, 1, 0], [0, 1, 1], [0, 0, 3]])).all()
    # batch accumulation == one-shot
    a = M.confusion_matrix(P3[:1], T3[:1], 3) + M.confusion_matrix(P3[1:], T3[1:], 3)
    assert (a == CM3).all()


def test_confusion_matrix_ignore_inside_class_range_and_garbage_pred_at_ignore():
    t = _a([[0, 1], [1, 1]])
    p = _a([[0, 1], [0, 200]])  # pred 200 sits on an ignored pixel: must not raise
    t[1, 1] = 1
    cm = M.confusion_matrix(p, np.where(np.arange(4).reshape(2, 2) == 3, IGN, t), 2, IGN)
    assert (cm == _a([[1, 0], [1, 1]])).all()


def test_confusion_matrix_rejects_out_of_range():
    with pytest.raises(ValueError):
        M.confusion_matrix(_a([[0, 3]]), _a([[0, 1]]), 3)
    with pytest.raises(ValueError):
        M.confusion_matrix(_a([[0, 1]]), _a([[0, 7]]), 3, IGN)


def test_per_class_iou_and_miou_3x3():
    iou = M.per_class_iou(CM3)
    np.testing.assert_allclose(iou, [2 / 3, 1 / 2, 3 / 4])
    assert M.miou(CM3) == pytest.approx(23 / 36)


def test_miou_class_absent_everywhere_is_dropped_pred_only_class_counts():
    cm = np.zeros((4, 4), dtype=np.int64)
    cm[:3, :3] = CM3
    iou = M.per_class_iou(cm)
    assert math.isnan(iou[3])
    assert M.miou(cm) == pytest.approx(23 / 36)
    # class 3 never in target but predicted once (target 2 -> pred 3): IoU 0, counted
    cm2 = cm.copy()
    cm2[2, 2] -= 1
    cm2[2, 3] += 1
    # IoU2: tp 2, row sum 3, col sum 1+2 = 3 -> 2/4 ; IoU3 = 0 ; IoU0 = 2/3, IoU1 = 1/2
    np.testing.assert_allclose(M.per_class_iou(cm2), [2 / 3, 1 / 2, 1 / 2, 0.0])
    assert M.miou(cm2) == pytest.approx((2 / 3 + 1 / 2 + 1 / 2 + 0) / 4)


def test_miou_empty_is_nan():
    assert math.isnan(M.miou(np.zeros((2, 2), dtype=np.int64)))


def test_per_class_dict_omits_nan():
    cm = np.zeros((3, 3), dtype=np.int64)
    cm[0, 0] = 4
    cm[1, 0] = 1
    assert M.per_class_dict(cm) == {0: pytest.approx(4 / 5), 1: 0.0}


# ---------------------------------------------------------------- boundary IoU, 8x8

def _square(r0, r1, c0, c1, n=8):
    m = np.zeros((n, n), dtype=np.int64)
    m[r0:r1 + 1, c0:c1 + 1] = 1
    return m


def test_boundary_iou_8x8_shifted_square_d1():
    gt = _square(2, 5, 2, 5)
    pr = _square(2, 5, 3, 6)
    per, mean = M.boundary_iou(pr, gt, 2, IGN, d_px=1)
    # class 1: both rings have 12 px, 6 shared -> 6/18. class 0: hand count 38/52.
    assert per[1] == pytest.approx(6 / 18)
    assert per[0] == pytest.approx(38 / 52)
    assert mean == pytest.approx((38 / 52 + 1 / 3) / 2)


def test_boundary_iou_perfect_prediction_is_one():
    gt = _square(2, 5, 2, 5)
    per, mean = M.boundary_iou(gt, gt, 2, IGN, d_px=2)
    np.testing.assert_allclose(per, [1.0, 1.0])
    assert mean == 1.0


def test_boundary_iou_d_larger_than_object_equals_plain_iou():
    gt = _square(3, 4, 3, 4)  # 2x2 object
    pr = _square(3, 4, 4, 5)  # shifted by one column, overlap 2 px, union 6
    for d in (3, 10):
        per, _ = M.boundary_iou(pr, gt, 2, IGN, d_px=d)
        assert per[1] == pytest.approx(2 / 6)  # band = whole object = ordinary IoU
        assert per[0] == pytest.approx(58 / 62)  # background band = whole background
    # and the ordinary IoU really is 2/6
    assert M.per_class_iou(M.confusion_matrix(pr, gt, 2))[1] == pytest.approx(2 / 6)


def test_boundary_iou_border_handling_and_empty_union():
    full = np.ones((8, 8), dtype=np.int64)
    inter, union = M.boundary_counts(full, full, 2, IGN, d_px=1)
    assert union[1] == 28 and inter[1] == 28  # tile frame counts as boundary (official behaviour)
    assert union[0] == 0
    per, mean = M.boundary_iou(full, full, 2, IGN, d_px=1, border_is_boundary=False)
    assert math.isnan(per[1]) and math.isnan(per[0]) and math.isnan(mean)


def test_boundary_iou_ignore_pixels_do_not_count_or_create_contours():
    gt = np.ones((8, 8), dtype=np.int64)
    gt[3:5, 3:5] = IGN  # hole in the middle
    pr = np.ones((8, 8), dtype=np.int64)  # prediction covers the hole too
    inter, union = M.boundary_counts(pr, gt, 2, IGN, d_px=1)
    assert (inter[1], union[1]) == (28, 28)  # only the tile frame; the hole adds nothing
    # garbage predictions on ignored pixels are irrelevant
    pr2 = pr.copy()
    pr2[3:5, 3:5] = 0
    assert tuple(x[1] for x in M.boundary_counts(pr2, gt, 2, IGN, d_px=1)) == (28, 28)
    assert M.boundary_counts(pr2, gt, 2, IGN, d_px=1)[1][0] == 0


def test_boundary_counts_accumulate_over_batch():
    gt = np.stack([_square(2, 5, 2, 5), _square(3, 4, 3, 4)])
    pr = np.stack([_square(2, 5, 3, 6), _square(3, 4, 4, 5)])
    i1, u1 = M.boundary_counts(pr, gt, 2, IGN, 1)
    i2 = sum(M.boundary_counts(pr[k], gt[k], 2, IGN, 1)[0] for k in range(2))
    u2 = sum(M.boundary_counts(pr[k], gt[k], 2, IGN, 1)[1] for k in range(2))
    assert (i1 == i2).all() and (u1 == u2).all()


def test_boundary_d_helpers():
    assert M.boundary_d_px(1.2) == 3
    assert M.boundary_d_px(5.0) == 5
    assert M.boundary_d_px(5.1) == 6
    assert M.boundary_d_diagonal(512, 512) == 14
    with pytest.raises(ValueError):
        M.boundary_iou(P3, T3, 3, IGN, d_px=0)


def _naive_band(mask, d, ignore):
    h, w = mask.shape
    out = np.zeros_like(mask)
    for i in range(h):
        for j in range(w):
            if not mask[i, j]:
                continue
            for di in range(-d, d + 1):
                for dj in range(-d, d + 1):
                    ii, jj = i + di, j + dj
                    inside = 0 <= ii < h and 0 <= jj < w
                    if not inside or (not mask[ii, jj] and not ignore[ii, jj]):
                        out[i, j] = True
    return out


@pytest.mark.parametrize("d", [1, 2, 3])
def test_boundary_band_matches_naive_chebyshev_reference(d):
    rng = np.random.default_rng(d)
    t = rng.integers(0, 3, (12, 12))
    t[rng.random((12, 12)) < 0.1] = IGN
    p = rng.integers(0, 3, (12, 12))
    inter, union = M.boundary_counts(p, t, 3, IGN, d)
    ign = t == IGN
    for c in range(3):
        g = _naive_band(t == c, d, ign)
        q = _naive_band((p == c) & ~ign, d, ign)
        assert inter[c] == (g & q).sum() and union[c] == (g | q).sum()


# ---------------------------------------------------------------- memorisation rate

def test_memorisation_3x3_with_ignore():
    noisy = _a([[0, 0, 1], [0, 1, 1], [2, 2, IGN]])
    clean = _a([[0, 1, 1], [0, 0, 1], [2, 2, IGN]])
    # differing pixels: (0,1) noisy 0 / clean 1 ; (1,1) noisy 1 / clean 0
    pred = _a([[0, 0, 1], [0, 0, 1], [2, 2, 0]])  # (0,1) -> noisy (hit); (1,1) -> clean (miss)
    overall, per = M.memorisation_rate(pred, noisy, clean, IGN)
    assert overall == 0.5
    assert per == {1: 1.0, 0: 0.0}


def test_memorisation_pixels_ignored_in_either_target_are_excluded():
    noisy = _a([[IGN, 1, 1, 0]])
    clean = _a([[2, IGN, 0, 0]])
    pred = _a([[0, 0, 1, 0]])  # only pixel 2 counts (noisy 1 vs clean 0), predicted noisy
    overall, per = M.memorisation_rate(pred, noisy, clean, IGN, num_classes=3)
    assert overall == 1.0 and per == {0: 1.0}


def test_memorisation_8x8_per_class_fractions():
    clean = np.zeros((8, 8), dtype=np.int64)
    clean[4:] = 1
    noisy = clean.copy()
    noisy[0, :4] = 1  # 4 px clean 0 -> noisy 1
    noisy[7, :8] = 0  # 8 px clean 1 -> noisy 0
    pred = clean.copy()
    pred[0, :3] = 1  # memorises 3 of the 4
    pred[7, :2] = 0  # memorises 2 of the 8
    overall, per = M.memorisation_rate(pred, noisy, clean, IGN, num_classes=2)
    assert overall == pytest.approx(5 / 12)
    assert per == {0: pytest.approx(3 / 4), 1: pytest.approx(2 / 8)}


def test_memorisation_no_noise_is_nan_and_counts_accumulate():
    x = _a([[0, 1], [1, 0]])
    overall, per = M.memorisation_rate(x, x, x, IGN)
    assert math.isnan(overall) and per == {}
    noisy = _a([[1, 1], [1, 0]])
    h1, t1 = M.memorisation_counts(_a([[1, 1]]), noisy[:1], x[:1], 2, IGN)
    h2, t2 = M.memorisation_counts(_a([[1, 0]]), noisy[1:], x[1:], 2, IGN)
    assert M.memorisation_from_counts(h1 + h2, t1 + t2) == (1.0, {0: 1.0})


# ---------------------------------------------------------------- drop / retention

def test_drop_and_retention():
    clean = [0.80, 0.70, 0.60]
    cond = [0.60, 0.63, 0.30]
    np.testing.assert_allclose(M.paired_drop(clean, cond), [20.0, 7.0, 30.0])
    np.testing.assert_allclose(M.retention(clean, cond), [0.75, 0.9, 0.5])
    # mean of per-seed ratios, NOT ratio of means (0.51 / 0.70 = 0.7286)
    assert M.mean_retention(clean, cond) == pytest.approx((0.75 + 0.9 + 0.5) / 3)
    assert math.isnan(M.retention([0.0], [0.1])[0])
