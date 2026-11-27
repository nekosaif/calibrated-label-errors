"""Harness tests: pure-Python config tests always run; torch/lightning tests skip when those are missing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from harness_helpers import ROOT, SRC, has_torch, make_job, requires_torch  # noqa: E402,F401

pytest.importorskip("yaml")


@pytest.fixture
def job_file(tmp_path):
    def _write(job: dict, name: str = "job.json") -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(job))
        return p

    return _write


@pytest.fixture
def toy_masks(tmp_path, monkeypatch):
    """A GEOCV_DATA dir holding one toy shift/L2/r1 mask file (every train + val tile, labels rolled by 4 px)."""
    pytest.importorskip("torch")
    import numpy as np

    from geocv.config import REPO_ROOT, load_yaml
    from geocv.data.tiles import iter_clean_masks
    from geocv.noise.pack import build_header, clean_mask_sha, pack_masks, write_npz

    data = tmp_path / "data"
    (data / "masks").mkdir(parents=True)
    monkeypatch.setenv("GEOCV_DATA", str(data))
    ds_y = load_yaml(REPO_ROOT / "configs/datasets/toy.yaml")
    clean = {}
    for split in ("train", "validation"):
        for tid, m in iter_clean_masks(ds_y, split):
            clean[tid] = m
    noisy = {}
    for tid, m in clean.items():
        n = np.roll(m, (4, 4), axis=(0, 1)).copy()
        ign = m == 255
        n[(n == 255) & ~ign] = 0
        n[ign] = 255
        noisy[tid] = n
    hdr = build_header(noisy, dataset="toy", noise_type="shift", level="L2", knob=4.0, noise_seed=1,
                       clean_mask_sha=clean_mask_sha(clean, dataset="toy", ignore_index=255), ignore_index=255)
    hdr, packed = pack_masks(noisy, hdr)
    path = write_npz(data / "masks", hdr, packed)
    return {"data": data, "path": path, "clean": clean, "noisy": noisy}
