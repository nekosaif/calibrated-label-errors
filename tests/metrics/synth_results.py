"""Synthetic ``results/ours`` tree with known, closed-form paired drops.

drop(model, ds, cond, level, seed) in points = MODEL_OFF[m] + TYPE_BASE[cond] + DS_OFF[ds]
                                              + (seed - 3) * SEED_COEF[m]       (L1 = half of it)
clean mIoU (fraction) = DS_CLEAN[ds] + 0.02 * (seed - 3) + 0.01 * model_index
Frozen variant (SAT, DOFA, TM; clean + worst L2 only): clean - 0.05, drop = base + 1.5 + 0.5 * seed term.
25% subset variant (all models, clean only): clean - 0.10.
"""
from __future__ import annotations

import json
from pathlib import Path

MODELS = ["dinov3_sat", "dinov3_lvd", "dofa_l", "terramind_l", "resnet50"]
MODEL_OFF = dict(zip(MODELS, [0.0, 2.0, 1.0, 1.0, 4.0]))
SEED_COEF = dict(zip(MODELS, [1.0, 1.1, 1.2, 1.3, 1.4]))
TYPE_BASE = {"shift": 8.0, "coarse": 2.0, "boundary": 1.0, "omission": 5.0}
DS_OFF = {"burn_scars": 0.0, "flair2": 1.0}
DS_CLEAN = {"burn_scars": 0.70, "flair2": 0.50}
WORST = {"burn_scars": "shift", "flair2": "omission"}
SEEDS = [1, 2, 3, 4, 5]
FROZEN = ["dinov3_sat", "dofa_l", "terramind_l"]


def clean_miou(m: str, ds: str, s: int) -> float:
    return DS_CLEAN[ds] + 0.02 * (s - 3) + 0.01 * MODELS.index(m)


def drop_pts(m: str, ds: str, cond: str, level: str, s: int, frozen: bool = False) -> float:
    seed_term = (s - 3) * SEED_COEF[m]
    base = MODEL_OFF[m] + TYPE_BASE[cond] + DS_OFF[ds]
    if frozen:
        return base + 1.5 + 0.5 * seed_term
    d = base + seed_term
    return d / 2 if level == "L1" else d


def _write(root: Path, rid: str, job: dict, miou: float, done: bool = True, gpu: str = "rtx_pro_6000") -> None:
    d = root / rid
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps(job))
    (d / "metrics.json").write_text(json.dumps({
        "test_miou": miou, "per_class_iou": {"0": miou}, "boundary_miou_d": miou - 0.10,
        "boundary_miou_2pct": miou - 0.12, "val_miou_noisy_at_best": miou, "val_miou_clean_at_best": miou,
        "stop_epoch": 20, "best_epoch": 15, "peak_mem_gb": 10.0, "wall_min": 7.0, "n_params": 3.0e8}))
    (d / "manifest.json").write_text(json.dumps({
        "git_commit": "abc", "config_hash": "h", "mask_sha": "m", "subset_sha": "s", "host": "w1",
        "gpu_name": "NVIDIA RTX PRO 6000", "gpu_variant": gpu, "precision": "bf16", "wall_min": 7.0}))
    if done:
        (d / "DONE").write_text("")


def build(root: Path) -> int:
    """Create the tree under ``root`` (must exist); returns the number of run directories."""
    n = 0

    def job(m, ds, cond, level, s, ov=None, block="A1"):
        return {"model": m, "dataset": ds, "condition": cond, "level": level, "seed": s, "block": block,
                "overrides": {"frozen_encoder": False, "train_subset": None, "val_labels": "noisy", "lr_mult": 1.0,
                              "bands": None, "max_epochs": 50, "class_weighted": False, "init": "pretrained",
                              "keep_checkpoint": False, **(ov or {})}}

    for m in MODELS:
        for ds in DS_OFF:
            for s in SEEDS:
                c = clean_miou(m, ds, s)
                n += 1
                _write(root, f"r{n:04d}", job(m, ds, "clean", "clean", s), c)
                for cond in TYPE_BASE:
                    for level in ("L1", "L2"):
                        n += 1
                        _write(root, f"r{n:04d}", job(m, ds, cond, level, s), c - drop_pts(m, ds, cond, level, s) / 100)
                n += 1
                _write(root, f"r{n:04d}", job(m, ds, "clean", "clean", s, {"train_subset": 0.25}, "A4"), c - 0.10)
                if m in FROZEN:
                    n += 1
                    _write(root, f"r{n:04d}", job(m, ds, "clean", "clean", s, {"frozen_encoder": True}, "A3"), c - 0.05)
                    w = WORST[ds]
                    n += 1
                    _write(root, f"r{n:04d}", job(m, ds, w, "L2", s, {"frozen_encoder": True}, "A3"),
                           c - 0.05 - drop_pts(m, ds, w, "L2", s, frozen=True) / 100)
    return n
