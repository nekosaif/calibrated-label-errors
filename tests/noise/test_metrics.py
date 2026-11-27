from __future__ import annotations

import numpy as np
import pytest

from geocv.noise.metrics import (
    AgreementStats,
    boundary_band,
    boundary_counts,
    confusion_matrix,
    default_boundary_d,
    iou_from_confusion,
    miou_from_confusion,
)


def test_confusion_and_miou_hand_computed():
    clean = np.array([[0, 0, 1, 1], [2, 2, 1, 0]], np.uint8)  # ignore = 2
    noisy = np.array([[0, 1, 1, 1], [0, 1, 0, 0]], np.uint8)
    cm = confusion_matrix(clean, noisy, 2, 2)
    # valid pixels: (0,0)->0, (0,1)->1, (1,1)->1, (1,1)->1, (1,0)->0, (0,0)->0
    assert cm.tolist() == [[2, 1], [1, 2]]
    iou, present = iou_from_confusion(cm)
    assert present.tolist() == [True, True]
    assert iou == pytest.approx([2 / 4, 2 / 4])
    assert miou_from_confusion(cm) == pytest.approx(0.5)
    st = AgreementStats(2, 2)
    st.add(clean, noisy)
    assert st.pixel_change_rate == pytest.approx(2 / 6)
    assert st.per_class_iou == {0: 0.5, 1: 0.5}


def test_miou_averages_present_classes_only():
    clean = np.zeros((4, 4), np.uint8)
    noisy = clean.copy()
    noisy[0, 0] = 1
    cm = confusion_matrix(clean, noisy, 13, None)
    iou, present = iou_from_confusion(cm)
    assert present.sum() == 2  # class 1 is present in the noisy mask only
    assert miou_from_confusion(cm) == pytest.approx((15 / 16 + 0.0) / 2)
    assert miou_from_confusion(confusion_matrix(clean, clean, 13, None)) == 1.0


def test_labels_out_of_range_raise():
    with pytest.raises(ValueError):
        confusion_matrix(np.array([[5]]), np.array([[0]]), 2, None)


def test_default_boundary_d():
    assert default_boundary_d((512, 512)) == 14
    assert default_boundary_d((96, 96)) == 3
    assert default_boundary_d((4, 4)) == 1


def test_boundary_band_and_counts():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    band = boundary_band(m, 2)
    assert band[5, 5] and band[6, 6] and not band[9, 9]
    assert band.sum() == 100 - 36  # 10x10 minus the 6x6 interior
    # the image border counts as a boundary
    full = np.ones((10, 10), bool)
    assert boundary_band(full, 1).sum() == 36
    clean = np.where(m, 1, 0).astype(np.uint8)
    inter, union = boundary_counts(clean, clean, 2, None, 2)
    assert np.all(inter[union > 0] == union[union > 0])
    shifted = np.roll(clean, 3, axis=1)
    inter, union = boundary_counts(clean, shifted, 2, None, 2)
    assert np.all(inter < union)
    st = AgreementStats(2, None, boundary_d=2)
    st.add(clean, clean)
    assert st.boundary_miou == 1.0 and st.boundary_miou_drop == 0.0
    st2 = AgreementStats(2, None, boundary_d=2)
    st2.add(clean, shifted)
    assert 0.0 < st2.boundary_miou < 1.0
    assert st2.boundary_miou < st2.miou  # boundary IoU is stricter than mask IoU for a translation


def test_merge_equals_sequential(binary_tiles):
    tiles = list(binary_tiles.items())
    a = AgreementStats(2, 2, boundary_d=3)
    b1, b2 = AgreementStats(2, 2, boundary_d=3), AgreementStats(2, 2, boundary_d=3)
    for i, (tid, m) in enumerate(tiles):
        noisy = np.roll(m, 2, axis=0)
        noisy[noisy == 2] = 0  # rolled-in ignore pixels get a label...
        noisy[m == 2] = 2  # ...and the clean ignore pixels stay ignore
        a.add(m, noisy)
        (b1 if i % 2 else b2).add(m, noisy)
    b1.merge(b2)
    assert np.array_equal(a.cm, b1.cm) and a.changed == b1.changed and a.valid == b1.valid
    assert a.boundary_miou == pytest.approx(b1.boundary_miou)
