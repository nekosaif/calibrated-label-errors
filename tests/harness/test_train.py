"""Training-module behaviour: early stopping arithmetic, best-state restore, lr schedules, GB-2 data guard."""

from __future__ import annotations

import csv
import dataclasses
import io
import json

import pytest

from harness_helpers import ROOT, make_job, requires_torch

pytestmark = requires_torch


def _task(cfg, tmp_path, dm):
    from geocv.models import build_model
    from geocv.train import CurvesWriter, GeoCVTask

    model = build_model(cfg)
    curves = CurvesWriter(tmp_path / "curves.csv")
    return GeoCVTask(model, cfg, curves=curves, memcrops_loader=dm.memcrops_dataloader, progress_stream=io.StringIO()), curves


def test_early_stopping_patience_is_five_checks(tmp_path):
    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule
    from geocv.train import make_trainer

    cfg = resolve(Job.from_dict(make_job("toy", "toy", max_epochs=40)), ROOT)
    dm = GeoCVDataModule(cfg)
    dm.setup("fit")
    task, _ = _task(cfg, tmp_path, dm)
    trainer = make_trainer(cfg, accelerator="cpu")
    trainer.fit(task, datamodule=dm)
    stop = trainer.current_epoch
    rows = list(csv.DictReader((tmp_path / "curves.csv").open()))
    assert [int(r["epoch"]) for r in rows] == list(range(2, stop + 1, 2))
    assert task.best_state is not None and task.best_epoch >= 2
    if stop < 40:  # early stopped: 5 unimproved checks = 10 epochs after the best one
        assert stop == task.best_epoch + 10
    # restore gives back the best weights, not the last ones
    import torch

    last = {k: v.clone() for k, v in task.model.state_dict().items()}
    task.restore_best()
    restored = task.model.state_dict()
    assert all(torch.equal(restored[k], task.best_state[k]) for k in restored)
    if task.best_epoch != stop:
        assert any(not torch.equal(last[k], restored[k]) for k in last)


def test_no_early_stopping_runs_to_max_epochs(tmp_path):
    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule
    from geocv.train import make_trainer

    cfg = resolve(Job.from_dict(make_job("toy", "toy", max_epochs=6, early_stopping=False)), ROOT)
    dm = GeoCVDataModule(cfg)
    dm.setup("fit")
    task, _ = _task(cfg, tmp_path, dm)
    trainer = make_trainer(cfg, accelerator="cpu")
    assert not any(type(c).__name__ == "EarlyStopping" for c in trainer.callbacks)
    trainer.fit(task, datamodule=dm)
    assert trainer.current_epoch == 6 and len(task.history) == 3


@pytest.mark.parametrize("sched", [{"type": "cosine", "warmup_epochs": 1, "min_lr_ratio": 0.0},
                                   {"type": "plateau", "factor": 0.5, "patience_checks": 1}])
def test_lr_schedules_run(tmp_path, sched):
    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule
    from geocv.train import make_trainer

    base = resolve(Job.from_dict(make_job("toy", "toy", max_epochs=4, early_stopping=False)), ROOT)
    cfg = dataclasses.replace(base, train=dataclasses.replace(base.train, lr_schedule=sched))
    dm = GeoCVDataModule(cfg)
    dm.setup("fit")
    task, _ = _task(cfg, tmp_path, dm)
    trainer = make_trainer(cfg, accelerator="cpu")
    trainer.fit(task, datamodule=dm)
    lr = trainer.optimizers[0].param_groups[0]["lr"]
    assert trainer.current_epoch == 4 and 0.0 <= lr <= cfg.train.lr
    if sched["type"] == "cosine":
        assert lr < cfg.train.lr * 0.05  # decayed to the floor at the end


def test_adamw_only_over_trainable_params(tmp_path):
    import torch

    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule

    cfg = resolve(Job.from_dict(make_job("toy", "toy", frozen_encoder=True)), ROOT)
    dm = GeoCVDataModule(cfg)
    dm.setup("fit")
    task, _ = _task(cfg, tmp_path, dm)
    opt = task.configure_optimizers()
    assert isinstance(opt, torch.optim.AdamW) and opt.defaults["weight_decay"] == 0.01 and opt.defaults["lr"] == pytest.approx(2e-3)
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == task.model.n_trainable < task.model.n_params


def test_progress_line_roundtrip():
    from geocv.train import emit_progress, parse_progress

    buf = io.StringIO()
    line = emit_progress({"epoch": 2, "step": 10, "val_miou_noisy": 0.5, "val_miou_clean": float("nan"),
                          "train_loss": 0.1, "eta_min": 3.0}, buf)
    assert buf.getvalue().startswith("PROGRESS {") and parse_progress(line)["epoch"] == 2
    assert parse_progress("not a progress line") is None
    assert json.loads(line[len("PROGRESS "):])["step"] == 10


def test_geobench_tiles_need_the_tortilla(tmp_path):
    pytest.importorskip("geobench_v2")
    from geocv.data.tiles import GeoBenchTiles

    with pytest.raises(FileNotFoundError, match="from the machine that built it"):
        GeoBenchTiles("burn_scars", tmp_path, "train", ["B04", "B03", "B02"])
    with pytest.raises(ValueError):
        GeoBenchTiles("sen1floods11", tmp_path, "train", ["RED"])
