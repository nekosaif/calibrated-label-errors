"""Shared helpers for the harness tests (imported by conftest.py and the test modules)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def has_torch() -> bool:
    try:
        import torch  # noqa: F401
        import lightning  # noqa: F401
    except ImportError:
        return False
    return True


requires_torch = pytest.mark.skipif(not has_torch(), reason="torch / lightning not importable")


def make_job(model: str = "toy", dataset: str = "toy", condition: str = "clean", level: str = "clean", seed: int = 1,
             **overrides) -> dict:
    ov = {"frozen_encoder": False, "train_subset": None, "val_labels": "noisy", "lr_mult": 1.0, "bands": None,
          "max_epochs": 50, "class_weighted": False, "init": "pretrained", "early_stopping": True, "keep_checkpoint": False}
    ov.update(overrides)
    tag = f"-{level}" if level != "clean" else ""
    return {"job_id": f"t-{model}-{dataset}-{condition}{tag}-s{seed}", "block": "SMOKE", "model": model, "dataset": dataset,
            "condition": condition, "level": level, "seed": seed, "noise_seed": seed, "overrides": ov, "lane": "test"}
