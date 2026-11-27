"""Lightning training module: GB-2 recipe, dual-target validation, memorisation diagnostics, best state in RAM.

* AdamW (wd 0.01), lr schedule per ``cfg.train.lr_schedule`` (constant | cosine | plateau).
* CE loss with ``ignore_index`` (+ optional class weights, S2).
* A decoder that exposes ``matching_loss`` (``mask2former_full``, N11) adds its Hungarian-matched set loss with deep
  supervision to the per-pixel CE on its semantic logits (``use_matching_loss``, opt-in by the decoder impl only);
  validation, early stopping and the memorisation diagnostics keep reading the semantic logits.
* Validation every 2nd epoch on full 512 px tiles with 3x3 tiled inference, scored against the
  noisy AND the clean val labels (C26); early stopping (patience 5 checks) and checkpoint selection
  use ``cfg.train.val_target`` (noisy, or clean in A5).
* At every val check the memorisation diagnostics on the fixed 64-crop train subset (C22) go to
  ``curves.csv``; a ``PROGRESS {json}`` line goes to stdout.
* The best ``state_dict`` is kept in CPU RAM (no Lightning checkpointing).
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from typing import Any, Callable, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from geocv import metrics as M
from geocv.config import ResolvedConfig
from geocv.models.tiled import tiled_logits

try:
    import lightning as L
    from lightning.pytorch.callbacks import EarlyStopping
except ImportError:  # pragma: no cover
    import pytorch_lightning as L  # type: ignore[no-redef]
    from pytorch_lightning.callbacks import EarlyStopping  # type: ignore[no-redef]

CURVES_COLUMNS = ("epoch", "step", "val_miou_noisy", "val_miou_clean", "train_iou_vs_clean", "train_iou_vs_noisy",
                  "memorisation_rate", "memorisation_rate_per_class", "wall_s")
MONITOR = "val_target_miou"


def _f(x: float) -> str:
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.6f}"


class CurvesWriter:
    """Appends one row per validation check to ``curves.csv`` (header written on creation)."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = str(path)
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(CURVES_COLUMNS)

    def append(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([
                int(row["epoch"]), int(row["step"]), _f(row["val_miou_noisy"]), _f(row["val_miou_clean"]),
                _f(row["train_iou_vs_clean"]), _f(row["train_iou_vs_noisy"]), _f(row["memorisation_rate"]),
                json.dumps(row["memorisation_rate_per_class"], sort_keys=True), f"{float(row['wall_s']):.1f}",
            ])


def emit_progress(payload: dict[str, Any], stream=None) -> str:
    """``PROGRESS {json}`` line (the fleet agent parses these and POSTs /jobs/{id}/progress)."""
    line = "PROGRESS " + json.dumps(payload, sort_keys=True, allow_nan=True)
    out = stream or sys.stdout
    print(line, file=out, flush=True)
    return line


def parse_progress(line: str) -> dict[str, Any] | None:
    if not line.startswith("PROGRESS "):
        return None
    return json.loads(line[len("PROGRESS "):])


class GeoCVTask(L.LightningModule):
    def __init__(self, model: nn.Module, cfg: ResolvedConfig, *, curves: CurvesWriter,
                 memcrops_loader: Callable[[], DataLoader] | None, class_weights: torch.Tensor | None = None,
                 progress_stream=None, log_fn: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self.model, self.cfg, self.curves = model, cfg, curves
        self.memcrops_loader = memcrops_loader
        self.progress_stream = progress_stream
        self.log_fn = log_fn or (lambda s: None)
        # N14: overrides.loss swaps in a mitigation loss (geocv.losses); None keeps the cross-entropy.
        from geocv.losses import make_criterion

        self.criterion = make_criterion(getattr(cfg.overrides, "loss", None), class_weights, cfg.data.ignore_index)
        # N11 mask2former_full: the decoder carries the Mask2Former set loss; nothing else turns it on.
        self.use_matching_loss = callable(getattr(getattr(model, "decoder", None), "matching_loss", None))
        self.class_weights = class_weights
        C = cfg.data.num_classes
        self._cm_noisy = torch.zeros(C, C, dtype=torch.long)
        self._cm_clean = torch.zeros(C, C, dtype=torch.long)
        self._val_loss_sum, self._val_loss_n = 0.0, 0
        self._train_loss_sum, self._train_loss_n = 0.0, 0
        self.last_train_loss = float("nan")
        self.best_score = -math.inf
        self.best_epoch = -1
        self.best_state: dict[str, torch.Tensor] | None = None
        self.best_val: dict[str, float] = {"val_miou_noisy": float("nan"), "val_miou_clean": float("nan")}
        self.history: list[dict[str, Any]] = []
        self.t0 = time.time()

    # ------------------------------------------------------------------ train

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def on_train_start(self) -> None:
        self.t0 = time.time()

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        logits = self.model(batch["image"])
        loss = self.criterion(logits.float(), batch["mask"])
        if self.use_matching_loss:
            # Hungarian-matched class + mask + dice loss over every decoder layer of the forward just done, on top of
            # the per-pixel CE on the semantic-inference logits (kept so the validation / memorisation path trains too).
            loss = loss + self.model.decoder.matching_loss(batch["mask"], self.cfg.data.ignore_index, self.class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at epoch {self.current_epoch} step {self.global_step}")
        self._train_loss_sum += float(loss.detach())
        self._train_loss_n += 1
        return loss

    def on_train_epoch_end(self) -> None:
        if self._train_loss_n:
            self.last_train_loss = self._train_loss_sum / self._train_loss_n
        self._train_loss_sum, self._train_loss_n = 0.0, 0

    # ------------------------------------------------------------------ val

    def _predict_tiles(self, image: torch.Tensor) -> torch.Tensor:
        return tiled_logits(self.model, image, self.cfg.data.crop_size, self.cfg.data.n_tiles_per_axis)

    def on_validation_epoch_start(self) -> None:
        self._cm_noisy.zero_()
        self._cm_clean.zero_()
        self._val_loss_sum, self._val_loss_n = 0.0, 0

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        logits = self._predict_tiles(batch["image"])
        pred = logits.argmax(1)
        C, ign = self.cfg.data.num_classes, self.cfg.data.ignore_index
        self._cm_noisy += M.confusion_matrix(pred, batch["noisy"], C, ign).cpu()
        self._cm_clean += M.confusion_matrix(pred, batch["clean"], C, ign).cpu()
        self._val_loss_sum += float(self.criterion(logits, batch["mask"]))
        self._val_loss_n += 1

    @torch.no_grad()
    def memorisation_diagnostics(self) -> dict[str, Any]:
        """Train IoU vs clean / noisy and memorisation rate on the fixed crops (NaN rate if nothing differs)."""
        C, ign = self.cfg.data.num_classes, self.cfg.data.ignore_index
        cm_c = np.zeros((C, C), np.int64)
        cm_n = np.zeros((C, C), np.int64)
        hits = np.zeros(C, np.int64)
        total = np.zeros(C, np.int64)
        if self.memcrops_loader is not None:
            was_training = self.model.training
            self.model.eval()
            for batch in self.memcrops_loader():
                img = batch["image"].to(self.device)
                pred = self.model(img).argmax(1).cpu()
                cm_c += M.confusion_matrix(pred, batch["clean"], C, ign).numpy()
                cm_n += M.confusion_matrix(pred, batch["noisy"], C, ign).numpy()
                h, t = M.memorisation_counts(pred, batch["noisy"], batch["clean"], C, ign)
                hits, total = hits + h, total + t
            if was_training:
                self.model.train()
        rate, per_class = M.memorisation_from_counts(hits, total)
        return {"train_iou_vs_clean": M.miou(cm_c), "train_iou_vs_noisy": M.miou(cm_n),
                "memorisation_rate": rate, "memorisation_rate_per_class": {str(k): v for k, v in per_class.items()}}

    def on_validation_epoch_end(self) -> None:
        if getattr(self.trainer, "sanity_checking", False):
            return
        v_noisy, v_clean = M.miou(self._cm_noisy), M.miou(self._cm_clean)
        target = v_clean if self.cfg.train.val_target == "clean" else v_noisy
        val_loss = self._val_loss_sum / max(1, self._val_loss_n)
        diag = self.memorisation_diagnostics()
        epoch, step = int(self.current_epoch) + 1, int(self.global_step)
        wall = time.time() - self.t0
        row = {"epoch": epoch, "step": step, "val_miou_noisy": v_noisy, "val_miou_clean": v_clean, **diag, "wall_s": wall}
        self.curves.append(row)
        self.history.append(row)
        self.log(MONITOR, 0.0 if math.isnan(target) else target, prog_bar=False, logger=False, sync_dist=False)
        self.log("val_loss", val_loss, prog_bar=False, logger=False)
        if not math.isnan(target) and target > self.best_score:
            self.best_score, self.best_epoch = target, epoch
            self.best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
            self.best_val = {"val_miou_noisy": v_noisy, "val_miou_clean": v_clean}
        max_ep = int(self.trainer.max_epochs or self.cfg.train.max_epochs)
        eta_min = (wall / max(1, epoch)) * max(0, max_ep - epoch) / 60.0
        emit_progress({"epoch": epoch, "step": step, "val_miou_noisy": v_noisy, "val_miou_clean": v_clean,
                       "train_loss": self.last_train_loss, "eta_min": round(eta_min, 2)}, self.progress_stream)
        self.log_fn(f"epoch {epoch} step {step} val_miou_noisy {v_noisy:.4f} val_miou_clean {v_clean:.4f} "
                    f"train_loss {self.last_train_loss:.4f} mem_rate {diag['memorisation_rate']:.4f} wall {wall:.0f}s")

    # ------------------------------------------------------------------ optim

    def configure_optimizers(self):
        tc = self.cfg.train
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=tc.lr, weight_decay=tc.weight_decay)
        sched = dict(tc.lr_schedule or {"type": "constant"})
        kind = str(sched.get("type", "constant"))
        if kind == "constant":
            return opt
        if kind == "cosine":
            total = int(self.trainer.estimated_stepping_batches)
            steps_per_epoch = max(1, total // max(1, int(self.trainer.max_epochs or 1)))
            warm = int(round(float(sched.get("warmup_epochs", 0)) * steps_per_epoch))
            floor = float(sched.get("min_lr_ratio", 0.0))

            def lr_lambda(step: int) -> float:
                if warm and step < warm:
                    return (step + 1) / warm
                t = (step - warm) / max(1, total - warm)
                return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

            return {"optimizer": opt, "lr_scheduler": {"scheduler": torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda),
                                                       "interval": "step"}}
        if kind == "plateau":
            plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", factor=float(sched.get("factor", 0.1)), patience=int(sched.get("patience_checks", 2)))
            return {"optimizer": opt, "lr_scheduler": {"scheduler": plateau, "monitor": MONITOR, "interval": "epoch",
                                                       "frequency": tc.check_val_every_n_epoch, "strict": True}}
        raise ValueError(f"unknown lr_schedule type {kind!r} (constant | cosine | plateau)")

    # ------------------------------------------------------------------ restore

    def restore_best(self) -> int:
        """Load the best state_dict (falls back to the final weights if validation never ran)."""
        if self.best_state is None:
            self.log_fn("no validation check improved the target; keeping the final weights")
            return int(self.current_epoch) + 1
        self.model.load_state_dict(self.best_state)
        return self.best_epoch


def grad_accumulation() -> int:
    """``GEOCV_ACCUMULATE`` (lane option): split every optimizer step into k micro-batches of batch_size / k.

    Set per lane for the 12 GB and 16 GB cards on the sub-metre datasets (batch
    16 as two steps of 8). The effective batch, the learning rate and the run_id are unchanged (Lightning
    ``accumulate_grad_batches``); only the peak memory moves. 1 = off (default, every existing run).
    """
    k = int(os.environ.get("GEOCV_ACCUMULATE", "1") or 1)
    if k < 1:
        raise ValueError("GEOCV_ACCUMULATE must be >= 1")
    return k


def make_trainer(cfg: ResolvedConfig, *, accelerator: str, smoke: bool = False, max_epochs: int | None = None,
                 callbacks: list | None = None) -> L.Trainer:
    """Trainer with the harness contract: no logger, no checkpointing, no progress bar, val every 2nd epoch."""
    cbs = list(callbacks or [])
    if cfg.train.early_stopping:
        cbs.append(EarlyStopping(monitor=MONITOR, mode="max", patience=cfg.train.patience_checks,
                                 check_on_train_epoch_end=False, verbose=False))
    precision = cfg.train.precision if accelerator == "gpu" else "32-true"
    kw: dict[str, Any] = dict(
        accelerator=accelerator, devices=1, max_epochs=max_epochs or cfg.train.max_epochs,
        check_val_every_n_epoch=cfg.train.check_val_every_n_epoch, precision=precision, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0, callbacks=cbs, accumulate_grad_batches=grad_accumulation(),
    )
    if smoke:
        kw.update(limit_train_batches=2, limit_val_batches=1, max_epochs=max_epochs or 2)
    return L.Trainer(**kw)


@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable[dict[str, Any]], cfg: ResolvedConfig, device: torch.device, *,
             d_px: int, d_2pct: int, keep_qualitative: int = 0,
             on_batch: Callable[[Any, Any], None] | None = None) -> dict[str, Any]:
    """Clean-test metrics with 3x3 tiled inference: mIoU, per-class IoU, Boundary IoU at d_px and 2% diagonal.
    ``on_batch(pred, target)`` (N20, geocv.layer_diag.RegionConfusion.update) sees every batch's predictions and clean
    labels; None (every other job) changes nothing."""
    C, ign = cfg.data.num_classes, cfg.data.ignore_index
    cm = np.zeros((C, C), np.int64)
    b_inter, b_union = np.zeros(C, np.int64), np.zeros(C, np.int64)
    b2_inter, b2_union = np.zeros(C, np.int64), np.zeros(C, np.int64)
    qualitative: list[dict[str, Any]] = []
    model.eval()
    for batch in loader:
        img = batch["image"].to(device)
        pred = tiled_logits(model, img, cfg.data.crop_size, cfg.data.n_tiles_per_axis).argmax(1).cpu()
        target = batch["clean"]
        cm += M.confusion_matrix(pred, target, C, ign).numpy()
        i1, u1 = M.boundary_counts(pred, target, C, ign, d_px)
        i2, u2 = M.boundary_counts(pred, target, C, ign, d_2pct)
        b_inter, b_union, b2_inter, b2_union = b_inter + i1, b_union + u1, b2_inter + i2, b2_union + u2
        if on_batch is not None:
            on_batch(pred, target)
        for k in range(pred.shape[0]):
            if len(qualitative) >= keep_qualitative:
                break
            qualitative.append({"tile_id": str(batch["tile_id"][k]), "pred": pred[k].numpy().astype(np.int16),
                                "target": target[k].numpy().astype(np.int16)})
    per_class = M.per_class_iou(cm)
    b_per, b_mean = M.boundary_iou_from_counts(b_inter, b_union)
    b2_per, b2_mean = M.boundary_iou_from_counts(b2_inter, b2_union)
    return {"test_miou": M.miou(cm), "per_class_iou": {str(i): (None if math.isnan(v) else float(v)) for i, v in enumerate(per_class)},
            "boundary_miou_d": b_mean, "boundary_miou_2pct": b2_mean, "boundary_d_px": d_px, "boundary_d_2pct_px": d_2pct,
            "per_class_boundary_d": [float(v) for v in b_per], "per_class_boundary_2pct": [float(v) for v in b2_per],
            "confusion_matrix": cm.tolist(), "qualitative": qualitative}
