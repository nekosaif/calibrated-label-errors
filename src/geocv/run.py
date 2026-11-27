"""``python -m geocv.run --job job.json --out <dir>``: train one run and write the result files.

Order of writes: config_resolved.yaml, curves.csv, metrics.json,
per_class.csv, manifest.json, log.txt, DONE. ``--smoke`` trains 2 batches on a tiny val set
. Exit code 0 iff DONE was written.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from geocv.config import REPO_ROOT, Job, ResolvedConfig, is_gb10, resolve

RESULT_FILES = ("config_resolved.yaml", "curves.csv", "metrics.json", "per_class.csv", "manifest.json", "log.txt", "DONE")
MANIFEST_KEYS = ("git_commit", "config_hash", "mask_sha", "subset_sha", "host", "gpu_name", "gpu_variant", "driver",
                 "torch", "cuda", "cudnn", "precision", "compile", "deterministic", "mem_fraction", "slots_on_host",
                 "clock_cap", "wall_min", "peak_mem_gb", "alloc_conf")
METRICS_KEYS = ("test_miou", "per_class_iou", "boundary_miou_d", "boundary_miou_2pct", "val_miou_noisy_at_best",
                "val_miou_clean_at_best", "stop_epoch", "best_epoch", "peak_mem_gb", "wall_min", "n_params")


@dataclass
class RunResult:
    out_dir: Path
    done: bool
    files_written: list[str] = field(default_factory=list)
    metrics: dict[str, Any] | None = None
    error: str | None = None

    @property
    def exit_code(self) -> int:
        return 0 if self.done else 1


# ----------------------------------------------------------------------------- environment helpers


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import lightning as L

        L.seed_everything(seed, workers=True, verbose=False)
    except ImportError:  # pragma: no cover
        pass


def apply_memory_guard() -> float | None:
    """GB10 only: ``torch.cuda.set_per_process_memory_fraction(GEOCV_MEM_FRAC)``."""
    import torch

    if not (torch.cuda.is_available() and is_gb10()):
        return None
    frac = float(os.environ.get("GEOCV_MEM_FRAC", "0.30"))
    torch.cuda.set_per_process_memory_fraction(frac)
    return frac


def configure_offline_hub() -> None:
    """Weights come from the local HF cache (~/hf); never download unless GEOCV_ALLOW_DOWNLOAD=1."""
    home = Path(os.environ.get("HF_HOME", str(Path.home() / "hf")))
    os.environ.setdefault("HF_HOME", str(home))
    if os.environ.get("GEOCV_ALLOW_DOWNLOAD", "0") != "1":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def git_commit(repo_root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover
        return None


def nvidia_driver() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return None


def gpu_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"gpu_name": None, "gpu_variant": None, "cuda": None, "cudnn": None}
    p = torch.cuda.get_device_properties(0)
    variant = os.environ.get("GEOCV_GPU_VARIANT") or f"{p.name} {p.total_memory / 2**30:.0f}GiB sm_{p.major}{p.minor}"
    return {"gpu_name": p.name, "gpu_variant": variant, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version()}


def set_determinism() -> dict[str, Any]:
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"cudnn_deterministic": True, "cudnn_benchmark": False, "use_deterministic_algorithms": False,
            "seed_workers": True}


# ----------------------------------------------------------------------------- the run


class _Writer:
    """Writes result files in order and remembers the order."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir, self.order = out_dir, []

    def path(self, name: str) -> Path:
        return self.out_dir / name

    def text(self, name: str, content: str) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        self.order.append(name)
        return p

    def created(self, name: str) -> None:
        self.order.append(name)


def _stdout_is(path: Path) -> bool:
    """True when stdout is already redirected to ``path`` (the fleet agent pipes the harness into out/log.txt)."""
    try:
        a, b = os.fstat(sys.stdout.fileno()), os.stat(path)
    except (OSError, ValueError, AttributeError, io.UnsupportedOperation):
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _prepare_out_dir(out_dir: Path, force: bool) -> None:
    if (out_dir / "DONE").exists() and not force:
        raise FileExistsError(f"{out_dir} already holds DONE; refuse to overwrite a finished run (use --force)")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in RESULT_FILES:
        if name == "log.txt" and _stdout_is(out_dir / name):
            continue  # agent mode: the log is being streamed into this very file; keep it
        (out_dir / name).unlink(missing_ok=True)
    for sub in ("qualitative", "checkpoints"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)


def _write_log(writer: "_Writer", log_buf: io.StringIO) -> None:
    """``log.txt``: the buffered log, unless stdout already streams into out/log.txt (agent mode)."""
    if _stdout_is(writer.path("log.txt")):
        sys.stdout.flush()
        writer.created("log.txt")
        return
    writer.text("log.txt", log_buf.getvalue())


def _env_section(precision_used: str) -> dict[str, Any]:
    import torch

    g = gpu_info()
    return {"torch": str(torch.__version__), "cuda": g["cuda"], "cudnn": g["cudnn"], "python": platform.python_version(),
            "precision_used": precision_used, "host": socket.gethostname(), "machine": platform.machine()}


def _save_qualitative(out_dir: Path, samples: list[dict[str, Any]]) -> list[str]:
    written: list[str] = []
    qdir = out_dir / "qualitative"
    qdir.mkdir(exist_ok=True)
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        Image = None
    for s in samples[:8]:
        tid = str(s["tile_id"]).replace("/", "_")
        for kind in ("pred", "target"):
            arr = np.asarray(s[kind])
            if Image is not None and arr.min() >= 0 and arr.max() <= 255:
                p = qdir / f"{tid}_{kind}.png"
                Image.fromarray(arr.astype(np.uint8)).save(p)
            else:
                p = qdir / f"{tid}_{kind}.npy"
                np.save(p, arr)
            written.append(str(p.relative_to(out_dir)))
    return written


def run_job(job_path: str | os.PathLike, out_dir: str | os.PathLike, *, smoke: bool = False,
            repo_root: Path = REPO_ROOT, accelerator: str | None = None, force: bool = False,
            progress_stream=None) -> RunResult:
    out = Path(out_dir)
    log_buf = io.StringIO()
    logger = logging.getLogger(f"geocv.run.{id(log_buf)}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(log_buf), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    writer = _Writer(out)
    result = RunResult(out_dir=out, done=False)
    t_start = time.time()
    try:
        _prepare_out_dir(out, force)
        configure_offline_hub()
        import torch

        job = Job.load(job_path)
        cfg: ResolvedConfig = resolve(job, repo_root, smoke=smoke)
        if cfg.run_id_job and cfg.run_id_job != cfg.run_id:
            logger.warning("run_id in job.json (%s) differs from the recomputed one (%s): config_hash/mask/subset "
                           "artefacts changed since the grid was bound", cfg.run_id_job, cfg.run_id)
        seed_everything(cfg.seed)
        det = set_determinism()
        mem_frac = apply_memory_guard()
        acc = accelerator or ("gpu" if torch.cuda.is_available() else "cpu")
        device = torch.device("cuda:0" if acc == "gpu" else "cpu")
        precision_used = cfg.train.precision if acc == "gpu" else "32-true"
        logger.info("job %s run_id %s model %s dataset %s condition %s %s seed %d (%s, %s)", cfg.job_id, cfg.run_id,
                    cfg.model_name, cfg.dataset_name, cfg.noise.condition, cfg.noise.level, cfg.seed, acc, precision_used)

        # 1. config_resolved.yaml
        resolved = cfg.to_dict()
        resolved["env"] = _env_section(precision_used)
        writer.text("config_resolved.yaml", yaml.safe_dump(resolved, sort_keys=False, default_flow_style=False))

        # data + model
        from geocv.data import build_datamodule
        from geocv.models import build_model
        from geocv.train import CurvesWriter, GeoCVTask, evaluate, make_trainer

        dm = build_datamodule(cfg, smoke=smoke)
        dm.setup("fit")
        logger.info("train tiles %d, val tiles %d, memcrops %d, mask %s", len(dm.train_idx), len(dm.val_idx),
                    len(dm.memcrops), cfg.noise.mask_path)
        model = build_model(cfg).to(device)
        logger.info("params %d (trainable %d), frozen_encoder %s", model.n_params, model.n_trainable, cfg.model.frozen_encoder)
        # N20 layer ablation: the realised trainable backbone parameters are checked against the job, and the
        # diagnostics keep a CPU copy of the pretrained backbone. Neither override set (every other job): nothing here.
        fb, want_diag = getattr(cfg.overrides, "freeze_blocks", None), bool(getattr(cfg.overrides, "layer_diag", False))
        freeze_info: dict[str, Any] | None = None
        theta0 = None
        if fb is not None or want_diag:
            from geocv import layer_diag as LD

            freeze_info = LD.check_freeze(model, fb, cfg.model.frozen_encoder, need_vit=want_diag)
            freeze_info["layer_diag"] = want_diag
            logger.info("layer ablation: freeze_blocks %s, encoder depth %s, trainable encoder blocks %s, trainable "
                        "encoder params %d of %d, layer_diag %s", fb, freeze_info["encoder_depth"],
                        freeze_info["n_trainable_encoder_blocks"], freeze_info["n_trainable_encoder_params"],
                        freeze_info["n_encoder_params"], want_diag)
            if want_diag:
                theta0 = LD.snapshot(model.encoder.raw)
        if cfg.model.input_adaptation:
            ia = cfg.model.input_adaptation
            logger.info("first conv %s from %s: input %s <- pretrained %s (None = random init)", ia["scheme"],
                        (cfg.model.encoder.pretrained_weights or {}).get("enum"), cfg.model.bands, ia["from_pretrained"])
        weights = dm.class_weights()
        if weights is not None:
            logger.info("class weights %s", [round(float(w), 4) for w in weights])

        # 2. curves.csv (created before training, appended at every val check)
        curves = CurvesWriter(writer.path("curves.csv"))
        writer.created("curves.csv")
        task = GeoCVTask(model, cfg, curves=curves, memcrops_loader=dm.memcrops_dataloader, class_weights=weights,
                         progress_stream=progress_stream, log_fn=logger.info)
        trainer = make_trainer(cfg, accelerator=acc, smoke=smoke)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        trainer.fit(task, datamodule=dm)
        stop_epoch = int(trainer.current_epoch)
        best_epoch = task.restore_best()
        logger.info("training stopped after epoch %d; best epoch %d (%s val mIoU %.4f)", stop_epoch, best_epoch,
                    cfg.train.val_target, task.best_score)

        # test on the clean test set
        dm.setup("test")
        d_px = cfg.data.subsets.boundary_d_px
        from geocv.metrics import boundary_d_diagonal

        d_2pct = boundary_d_diagonal(cfg.data.tile_size, cfg.data.tile_size)
        model.to(device)
        region = None
        if theta0 is not None:
            region = LD.RegionConfusion(cfg.data.num_classes, cfg.data.ignore_index, d_px)
        ev = evaluate(model, dm.test_dataloader(), cfg, device, d_px=d_px, d_2pct=d_2pct,
                      keep_qualitative=8 if cfg.keep_checkpoint else 0,
                      **({"on_batch": region.update} if region is not None else {}))
        peak_gb = float(torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else 0.0
        wall_min = (time.time() - t_start) / 60.0
        # N20: per-layer diagnostics on the selected weights, after the run's own wall time and peak memory are taken
        # (wall_min and peak_mem_gb keep their meaning; the diagnostics report their own time and peak)
        diag = None
        if theta0 is not None:
            diag = LD.run_diagnostics(model, theta0, dm, cfg, device, region, ev["confusion_matrix"], freeze_info,
                                      log=logger.info)
            theta0 = None

        # 3. metrics.json
        metrics = {
            "test_miou": ev["test_miou"], "per_class_iou": ev["per_class_iou"],
            "boundary_miou_d": ev["boundary_miou_d"], "boundary_miou_2pct": ev["boundary_miou_2pct"],
            "val_miou_noisy_at_best": task.best_val["val_miou_noisy"], "val_miou_clean_at_best": task.best_val["val_miou_clean"],
            "stop_epoch": stop_epoch, "best_epoch": best_epoch, "peak_mem_gb": round(peak_gb, 4),
            "wall_min": round(wall_min, 3), "n_params": int(model.n_params),
            "boundary_d_px": d_px, "boundary_d_2pct_px": d_2pct, "n_trainable_params": int(model.n_trainable),
            "val_target": cfg.train.val_target, "n_val_checks": len(task.history),
        }
        if diag is not None:
            metrics["layer_diag"] = diag
        writer.text("metrics.json", json.dumps(_json_safe(metrics), indent=1) + "\n")

        # 4. per_class.csv
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["class_id", "class_name", "test_iou", "boundary_iou_d", "boundary_iou_2pct"])
        for i in range(cfg.data.num_classes):
            name = cfg.data.class_names[i] if i < len(cfg.data.class_names) else str(i)
            w.writerow([i, name, _fmt(ev["per_class_iou"].get(str(i))), _fmt(ev["per_class_boundary_d"][i]),
                        _fmt(ev["per_class_boundary_2pct"][i])])
        writer.text("per_class.csv", buf.getvalue())

        # 5. manifest.json
        g = gpu_info()
        manifest = {
            "git_commit": git_commit(repo_root), "config_hash": cfg.config_hash, "mask_sha": cfg.noise.mask_sha,
            "subset_sha": cfg.subset_sha, "host": socket.gethostname(), "gpu_name": g["gpu_name"],
            "gpu_variant": g["gpu_variant"], "driver": nvidia_driver(), "torch": str(torch.__version__), "cuda": g["cuda"],
            "cudnn": g["cudnn"], "precision": precision_used, "compile": False, "deterministic": det,
            "mem_fraction": mem_frac, "slots_on_host": _first_int_env("GEOCV_SLOTS_ON_HOST", "GEOCV_SLOTS"), "clock_cap": os.environ.get("GEOCV_CLOCK_CAP"),
            "wall_min": round(wall_min, 3), "peak_mem_gb": round(peak_gb, 4),
            # the allocator setting the agent passes (interactive vs service runs looked identical)
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        }
        assert tuple(manifest) == MANIFEST_KEYS
        if freeze_info is not None:   # N20: what was trainable in the backbone, as realised (after MANIFEST_KEYS)
            manifest.update({k: freeze_info[k] for k in LD.MANIFEST_KEYS})
        writer.text("manifest.json", json.dumps(manifest, indent=1) + "\n")

        # optional artefacts (kept runs only)
        if cfg.keep_checkpoint:
            ck = out / "checkpoints" / f"{cfg.run_id}.pt"
            ck.parent.mkdir(exist_ok=True)
            state = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in model.state_dict().items()}
            torch.save({"state_dict": state, "run_id": cfg.run_id, "config_hash": cfg.config_hash}, ck)
            writer.created(str(ck.relative_to(out)))
            for q in _save_qualitative(out, ev["qualitative"]):
                writer.created(q)

        # 6. log.txt, 7. DONE
        logger.info("wall %.2f min, peak mem %.2f GiB, test mIoU %.4f", wall_min, peak_gb, ev["test_miou"])
        _write_log(writer, log_buf)
        writer.text("DONE", "")
        result.done, result.metrics = True, metrics
    except BaseException as e:  # noqa: BLE001 - every failure must leave a log and a non-zero exit
        result.error = f"{type(e).__name__}: {e}"
        logger.error("run failed: %s\n%s", result.error, traceback.format_exc())
        try:
            out.mkdir(parents=True, exist_ok=True)
            _write_log(writer, log_buf)
        except OSError:  # pragma: no cover
            pass
        if isinstance(e, KeyboardInterrupt):
            raise
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
    result.files_written = list(writer.order)
    return result


def _int_env(name: str) -> int | None:
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else None


def _first_int_env(*names: str) -> int | None:
    """First set integer among ``names`` (the agent exports GEOCV_SLOTS_ON_HOST; GEOCV_SLOTS is the manual form)."""
    for n in names:
        v = _int_env(n)
        if v is not None:
            return v
    return None


def _fmt(v: Any) -> str:
    return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.6f}"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GeoCV training harness")
    ap.add_argument("--job", required=True, help="job.json")
    ap.add_argument("--out", required=True, help="run directory, e.g. results/ours/<run_id>/")
    ap.add_argument("--smoke", action="store_true", help="2 train batches, tiny val/test")
    ap.add_argument("--accelerator", choices=["cpu", "gpu"], default=None, help="default: gpu if available")
    ap.add_argument("--force", action="store_true", help="overwrite a run dir that already has DONE")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    a = ap.parse_args(argv)
    res = run_job(a.job, a.out, smoke=a.smoke, repo_root=Path(a.repo_root), accelerator=a.accelerator, force=a.force)
    return res.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
