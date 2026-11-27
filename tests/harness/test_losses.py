"""N14 mitigation losses (geocv.losses) and the loss override's run_id rule."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from geocv import losses as L  # noqa: E402
from geocv.config import ConfigError, Overrides  # noqa: E402


def _batch(c=4, ign=255):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, c, 8, 8, generator=g)
    target = torch.randint(0, c, (2, 8, 8), generator=g)
    target[0, :2] = ign
    return logits, target


def test_bootstrap_beta_one_is_cross_entropy():
    logits, target = _batch()
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)(logits, target)
    assert torch.allclose(L.SoftBootstrap(None, 255, beta=1.0)(logits, target), ce, atol=1e-6)


def test_gce_small_q_approaches_cross_entropy_and_q_one_is_mae():
    logits, target = _batch()
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)(logits, target)
    assert abs(float(L.GeneralizedCE(None, 255, q=1e-4)(logits, target)) - float(ce)) < 1e-2
    p = torch.softmax(logits, 1)
    valid = target != 255
    py = p.gather(1, torch.where(valid, target, 0).unsqueeze(1)).squeeze(1)
    assert math.isclose(float(L.GeneralizedCE(None, 255, q=1.0)(logits, target)), float((1 - py)[valid].mean()), rel_tol=1e-5)


def test_ignore_pixels_do_not_contribute_and_grads_flow():
    logits, target = _batch()
    for crit in (L.GeneralizedCE(None, 255), L.SoftBootstrap(None, 255)):
        x = logits.clone().requires_grad_(True)
        crit(x, target).backward()
        assert torch.all(x.grad[0, :, :2] == 0) and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_class_weights_and_factory():
    logits, target = _batch()
    w = torch.tensor([1.0, 2.0, 0.5, 1.0])
    assert isinstance(L.make_criterion(None, w, 255), torch.nn.CrossEntropyLoss)
    assert float(L.make_criterion("gce", w, 255)(logits, target)) > 0
    assert float(L.make_criterion("bootstrap", w, 255)(logits, target)) > 0
    with pytest.raises(ValueError):
        L.make_criterion("mae", None, 255)


def test_loss_override_validated_and_absent_by_default():
    assert Overrides().loss is None
    assert Overrides.from_dict({"loss": "gce"}).loss == "gce"
    with pytest.raises(ConfigError):
        Overrides.from_dict({"loss": "focal"})
