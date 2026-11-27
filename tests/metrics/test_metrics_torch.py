"""Torch path of geocv.metrics (skipped when torch is not importable)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from geocv import metrics as M  # noqa: E402

T3 = [[0, 0, 1], [0, 1, 1], [2, 2, 2]]
P3 = [[0, 1, 1], [0, 1, 2], [2, 2, 2]]


def test_confusion_matrix_tensor_matches_numpy_and_is_long():
    cm = M.confusion_matrix(torch.tensor(P3), torch.tensor(T3), 3)
    assert isinstance(cm, torch.Tensor) and cm.dtype == torch.int64
    assert (cm.numpy() == M.confusion_matrix(np.array(P3), np.array(T3), 3)).all()


def test_confusion_matrix_tensor_batch_and_ignore():
    t = torch.tensor([T3, T3])
    t[1, 0, 0] = 255
    p = torch.tensor([P3, P3])
    cm = M.confusion_matrix(p, t, 3, 255)
    ref = M.confusion_matrix(p.numpy(), t.numpy(), 3, 255)
    assert (cm.numpy() == ref).all() and cm.sum() == 17


def test_confusion_matrix_tensor_range_check():
    with pytest.raises(ValueError):
        M.confusion_matrix(torch.tensor([[0, 5]]), torch.tensor([[0, 1]]), 3)


def test_miou_and_boundary_accept_tensors():
    cm = M.confusion_matrix(torch.tensor(P3), torch.tensor(T3), 3)
    assert M.miou(cm) == pytest.approx(23 / 36)
    gt = torch.zeros(8, 8, dtype=torch.long)
    gt[2:6, 2:6] = 1
    per, mean = M.boundary_iou(gt, gt, 2, 255, 2)
    assert mean == 1.0


def test_memorisation_accepts_tensors():
    clean = torch.tensor([[0, 1], [1, 0]])
    noisy = torch.tensor([[1, 1], [1, 0]])
    assert M.memorisation_rate(noisy, noisy, clean, 255)[0] == 1.0


def test_gpu_tensor_stays_on_device_if_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cm = M.confusion_matrix(torch.tensor(P3).cuda(), torch.tensor(T3).cuda(), 3)
    assert cm.is_cuda
