"""Knob calibration to a target noisy-vs-clean mIoU, plus the mask-generation CLI.

    python -m geocv.noise.calibrate --dataset burn_scars --masks-dir configs/datasets/burn_scars.yaml \
        --types all --levels L1,L2 --realisations 1-8 --out configs/masks/

``--masks-dir`` is either a directory of ``<tile_id>.npy`` clean masks or a dataset YAML, in
which case the GB-2 train + validation masks (or the fixed FLAIR-2 1000/250 ids) are read in
place through ``geocv.data`` (needs the dataset under ``$GEOCV_DATA`` and torch).

For every (type, level) the real-valued knob is found by bisection on
realisation ``--calibrate-on`` (default 1, D-7), then every requested
realisation (noise_seed = realisation index) is generated with that knob,
scored (mIoU, per-class IoU, flip rate, boundary mIoU drop) and written as
``<out>/<file_sha256>.npz`` plus a grid-named symlink ``<dataset>_<type>_<level>_r<seed>.npz``
(``artefacts.mask_path`` in configs/grid.yaml). The table goes to
``configs/noise/calibration_<dataset>.json`` and ``<file_sha256>  masks/<grid name>`` lines
are appended to ``configs/hashes.txt`` for ``grid.py bind-masks``. Exit code 1 when any
(type, level) could not reach its target; the table then lists it under ``failed``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from geocv.artefacts import append_hashes as _append_hashes
from geocv.noise.generators import KNOB_BOUNDS, corrupt
from geocv.noise.io import iter_masks
from geocv.noise.metrics import AgreementStats, default_boundary_d
from geocv.noise.pack import build_header, clean_mask_sha, file_sha256, pack_masks, write_npz
from geocv.noise.rng import ALL_TYPES, NOISE_TYPES, NoiseType

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TARGETS: dict[str, float] = {"L1": 0.85, "L2": 0.70}
DEFAULT_TOL = 0.01


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    n_classes: int
    ignore_index: int | None
    gsd_m: float | None  # ground sampling distance, for C21 d in metres


DATASET_PRESETS: dict[str, DatasetSpec] = {
    "burn_scars": DatasetSpec("burn_scars", 2, 2, 30.0),
    # FLAIR-2: 13 classes; the ignore value follows the GEO-Bench-2 config and must be passed explicitly.
    "flair2": DatasetSpec("flair2", 13, None, 0.2),
    "sen1floods11": DatasetSpec("sen1floods11", 2, -1, 10.0),
    # Extension datasets (D1..D7); ignore 255 in every chip layout and
    # the GEO-Bench-2 CloudSEN12 / SpaceNet 2 / Kuro Siwo tortillas as read by geocv.data.tiles (class 0 of SpaceNet 2
    # and Kuro Siwo is their own no-data entry, mapped to 255 there).
    "chesapeake": DatasetSpec("chesapeake", 4, 255, 1.0),
    "cloudsen12": DatasetSpec("cloudsen12", 4, 255, 10.0),
    "dfc2020": DatasetSpec("dfc2020", 8, 255, 10.0),
    "enviroatlas": DatasetSpec("enviroatlas", 4, 255, 1.0),
    "spacenet2": DatasetSpec("spacenet2", 2, 255, 0.3),
    "kuro_siwo": DatasetSpec("kuro_siwo", 3, 255, 10.0),
    "openearthmap": DatasetSpec("openearthmap", 8, 255, 0.5),
}
# N12: the realistic level LR is calibrated to the measured label mIoU of the real pairs
# (configs/noise/lr_level.json, written by geocv.noise.real_pairs lr-level); 0.55 is the placeholder until it is measured.
LR_LEVEL_FILE = REPO_ROOT / "configs" / "noise" / "lr_level.json"


def lr_target(path: Path = LR_LEVEL_FILE) -> float:
    """Target label mIoU of level LR: the value in configs/noise/lr_level.json, else the placeholder 0.55."""
    if path.is_file():
        return float(json.loads(path.read_text())["target_miou"])
    return 0.55


class CalibrationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- tile set
_SHARED: dict[str, "TileSet"] = {}


Params = Mapping[str, object]
_EvalJob = tuple[str, Sequence[str], NoiseType, float, int, int | None, bool, dict]


def _eval_tiles(args: _EvalJob) -> tuple[AgreementStats, dict[str, np.ndarray]]:
    key, tile_ids, noise_type, knob, noise_seed, boundary_d, collect, params = args
    ts = _SHARED[key]
    stats = AgreementStats(ts.n_classes, ts.ignore_index, boundary_d)
    out: dict[str, np.ndarray] = {}
    for tid in tile_ids:
        clean = ts.masks[tid]
        noisy = corrupt(
            clean, noise_type, knob, tile_id=tid, noise_seed=noise_seed, ignore_index=ts.ignore_index, params=params
        )
        stats.add(clean, noisy)
        if collect:
            out[tid] = noisy
    return stats, out


class TileSet:
    """Clean masks of one dataset split (train+val) with a worker pool for scoring knobs."""

    def __init__(self, masks: Mapping[str, np.ndarray], n_classes: int, ignore_index: int | None, workers: int = 1):
        if not masks:
            raise ValueError("empty tile set")
        self.masks = dict(masks)
        self.tile_ids = sorted(self.masks)
        self.n_classes = n_classes
        self.ignore_index = ignore_index
        self.workers = max(1, int(workers))
        self._validate()
        self._key = f"tileset-{id(self)}"
        self._pool = None

    def _validate(self) -> None:
        shapes = {m.shape for m in self.masks.values()}
        dtypes = {m.dtype for m in self.masks.values()}
        if len(dtypes) != 1:
            raise ValueError(f"masks must share one dtype, got {dtypes}")
        for tid, m in self.masks.items():
            if m.ndim != 2:
                raise ValueError(f"{tid}: mask must be 2-D")
            vals = np.unique(m)
            if self.ignore_index is not None:
                vals = vals[vals != self.ignore_index]
            if vals.size and (vals.min() < 0 or vals.max() >= self.n_classes):
                raise ValueError(f"{tid}: labels {vals.min()}..{vals.max()} outside [0, {self.n_classes}) (ignore={self.ignore_index})")
        self.shapes = shapes

    @property
    def tile_shape(self) -> tuple[int, int]:
        if len(self.shapes) != 1:
            raise ValueError("tiles have mixed shapes; pass boundary_d explicitly")
        return next(iter(self.shapes))

    def __enter__(self) -> "TileSet":
        _SHARED[self._key] = self
        if self.workers > 1:
            ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
            self._pool = ctx.Pool(self.workers)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
        _SHARED.pop(self._key, None)

    def evaluate(
        self,
        noise_type: NoiseType,
        knob: float,
        noise_seed: int,
        *,
        boundary_d: int | None = None,
        collect: bool = False,
        params: Params | None = None,
    ) -> tuple[AgreementStats, dict[str, np.ndarray]]:
        """Corrupt every tile and accumulate agreement stats (and the noisy masks if ``collect``)."""
        if self._key not in _SHARED:
            _SHARED[self._key] = self
        n_chunks = self.workers * 4 if self._pool is not None else 1
        chunks = [list(c) for c in np.array_split(np.array(self.tile_ids, dtype=object), n_chunks) if len(c)]
        p = dict(params or {})
        jobs: list[_EvalJob] = [
            (self._key, c, noise_type, float(knob), int(noise_seed), boundary_d, collect, p) for c in chunks
        ]
        results = self._pool.map(_eval_tiles, jobs) if self._pool is not None else [_eval_tiles(j) for j in jobs]
        total = AgreementStats(self.n_classes, self.ignore_index, boundary_d)
        masks: dict[str, np.ndarray] = {}
        for stats, out in results:
            total.merge(stats)
            masks.update(out)
        return total, masks


# --------------------------------------------------------------------------- bisection
@dataclass
class CalibrationResult:
    noise_type: NoiseType
    target: float
    tol: float
    noise_seed: int
    knob: float
    miou: float
    converged: bool
    iterations: int
    history: list[tuple[float, float]] = field(default_factory=list)  # (knob, miou)
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "type": self.noise_type,
            "target": self.target,
            "tolerance": self.tol,
            "calibrated_on_noise_seed": self.noise_seed,
            "knob": self.knob,
            "params": dict(self.params),
            "achieved_miou": self.miou,
            "converged": self.converged,
            "bisection_iters": self.iterations,
            "history": [{"knob": k, "miou": m} for k, m in self.history],
        }


def knob_resolution(noise_type: NoiseType) -> float:
    return 1e-4 if noise_type == "omission" else 1e-3


def calibrate(
    tiles: TileSet,
    noise_type: NoiseType,
    target: float,
    *,
    noise_seed: int = 1,
    tol: float = DEFAULT_TOL,
    bounds: tuple[float, float] | None = None,
    max_iter: int = 40,
    params: Params | None = None,
    log: Callable[[str], None] | None = None,
) -> CalibrationResult:
    """Bisection on the real-valued knob so that mIoU(noisy, clean) hits ``target`` within ``tol``.

    Stops early once within ``tol / 2`` (to leave margin for the other
    realisations) or when the bracket is narrower than the knob resolution.
    """
    if noise_type not in ALL_TYPES:
        raise ValueError(f"unknown noise type {noise_type!r}")
    params = dict(params or {})
    lo, hi = bounds if bounds is not None else KNOB_BOUNDS[noise_type]
    if noise_type != "omission" and bounds is None:   # every pixel-unit knob (the four types' three, and the N18 variants)
        hi = float(min(hi, max(2.0, min(tiles.tile_shape) / 2)))
    history: list[tuple[float, float]] = []

    def f(k: float) -> float:
        m = tiles.evaluate(noise_type, k, noise_seed, params=params)[0].miou
        history.append((k, m))
        if log:
            log(f"  {noise_type}: knob={k:.4f} mIoU={m:.4f}")
        return m

    m_lo, m_hi = f(lo), f(hi)
    if m_lo < target - tol:
        raise CalibrationError(f"{noise_type}: identity knob {lo} already gives mIoU {m_lo:.4f} < target {target}")
    if m_hi > target + tol:
        hint = (
            " (one class per tile cannot miss enough objects: raise --omission-classes-per-tile)"
            if noise_type == "omission"
            else "; raise the bound"
        )
        raise CalibrationError(
            f"{noise_type}: upper knob bound {hi} gives mIoU {m_hi:.4f} > target {target}{hint}"
        )
    res = knob_resolution(noise_type)
    it = 0
    while it < max_iter and hi - lo > res:
        it += 1
        mid = 0.5 * (lo + hi)
        m = f(mid)
        if abs(m - target) <= tol / 2:
            break
        if m > target:
            lo = mid
        else:
            hi = mid
    knob, miou = min(history, key=lambda km: (abs(km[1] - target), km[0]))
    return CalibrationResult(
        noise_type, target, tol, noise_seed, knob, miou, abs(miou - target) <= tol, it, history, params
    )


# --------------------------------------------------------------------------- CLI helpers
def parse_realisations(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out or len(set(out)) != len(out) or min(out) < 0:
        raise ValueError(f"bad realisation list {text!r}")
    return out


def parse_targets(text: str | None) -> dict[str, float]:
    if not text:
        return dict(DEFAULT_TARGETS)
    out: dict[str, float] = {}
    for part in text.split(","):
        level, val = part.split("=", 1)
        out[level.strip()] = float(val)
    return out


def load_tiles(masks_dir: str | os.PathLike, spec: DatasetSpec, workers: int, tiles_from: Path | None = None) -> TileSet:
    """Tiles from a directory of ``<tile_id>.npy`` masks, or from a dataset YAML (see ``iter_dataset_masks``).

    ``tiles_from`` (N16): a train/val list (``geocv.data.subsets`` JSON, e.g. ``<dataset>_realcov.json``) that
    restricts the tile set, so a level can be calibrated on exactly the tiles a real pair covers.
    """
    src = Path(masks_dir)
    if src.is_file() and src.suffix in (".yaml", ".yml"):
        masks = {tid: m for tid, m in iter_dataset_masks(src)}
    else:
        masks = {tid: m for tid, m in iter_masks(masks_dir)}
    if tiles_from is not None:
        from geocv.data.subsets import read_train_val_split

        train_ids, val_ids = read_train_val_split(Path(tiles_from))
        wanted = set(train_ids) | set(val_ids)
        missing = sorted(wanted - set(masks))
        if missing:
            raise KeyError(f"{tiles_from}: {len(missing)} listed tile ids are not in the tile set, e.g. {missing[:3]}")
        masks = {tid: m for tid, m in masks.items() if tid in wanted}
    return TileSet(masks, spec.n_classes, spec.ignore_index, workers=workers)


def iter_dataset_masks(ds_yaml: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Clean masks of every tile the harness will train or validate on, keyed by the harness tile_id.

    Mirrors ``geocv.data.datamodule``: the GB-2 ``train`` and ``validation`` splits, or, when the
    YAML fixes ``subsets.train_val`` (FLAIR-2 1000/250), only those ids out of the ``train`` split
    (C26: the mask file must cover train and val). Needs the dataset on disk and torch.
    """
    from geocv.config import load_yaml
    from geocv.data.subsets import read_train_val_split
    from geocv.data.tiles import iter_clean_masks

    ds_y = load_yaml(ds_yaml)
    train_val = (ds_y.get("subsets") or {}).get("train_val")
    if train_val:
        path = Path(str(train_val))
        if not path.is_absolute():
            path = REPO_ROOT / path
        train_ids, val_ids = read_train_val_split(path)
        wanted = set(train_ids) | set(val_ids)
        seen: set[str] = set()
        for tid, m in iter_clean_masks(ds_y, "train"):
            if tid in wanted:
                seen.add(tid)
                yield tid, m
        missing = sorted(wanted - seen)
        if missing:
            raise KeyError(f"{path}: {len(missing)} listed tile ids are not in the train split, e.g. {missing[:3]}")
        return
    for split in ("train", "validation"):
        yield from iter_clean_masks(ds_y, split)


def grid_mask_name(dataset: str, noise_type: str, level: str, noise_seed: int) -> str:
    """Basename of the grid's artefact name (``artefacts.mask_path`` in configs/grid.yaml)."""
    from geocv.config import mask_pattern

    rel = mask_pattern(REPO_ROOT).format(dataset=dataset, type=noise_type, level=level, noise_seed=noise_seed)
    return Path(rel).name


def publish_mask(path: Path, dataset: str, noise_type: str, level: str, noise_seed: int) -> tuple[Path, str, Path]:
    """Name the written mask after its file sha256 and add the grid-named symlink.

    One sha for everyone: ``mask_sha`` in the job (``grid.py bind-masks`` reads it from
    ``hashes.txt`` under the grid name), ``GET /artifacts/masks/<mask_sha>.npz`` on the
    server (which serves by file name), the agent's file check and the harness's run_id are
    all the sha256 of the file bytes. The header's payload ``mask_sha`` stays inside the
    file as the integrity check. Returns ``(<file_sha>.npz path, file_sha, alias path)``.
    """
    fsha = file_sha256(path)
    final = path.with_name(f"{fsha}.npz")
    if final != path:
        os.replace(path, final)
    alias = path.with_name(grid_mask_name(dataset, noise_type, level, noise_seed))
    if alias.is_symlink() or alias.exists():
        alias.unlink()
    alias.symlink_to(final.name)
    return final, fsha, alias


def append_hashes(hashes_path: Path, entries: Iterable[tuple[str, Path]]) -> None:
    """See geocv.artefacts.append_hashes (shared with geocv.data.subsets)."""
    _append_hashes(hashes_path, entries)


def run(
    *,
    spec: DatasetSpec,
    masks_dir: Path,
    types: Sequence[NoiseType],
    levels: Sequence[str],
    realisations: Sequence[int],
    out_dir: Path,
    calibration_out: Path,
    hashes_path: Path,
    targets: Mapping[str, float] = DEFAULT_TARGETS,
    tol: float = DEFAULT_TOL,
    calibrate_on: int = 1,
    boundary_d: int | None = None,
    workers: int = 1,
    type_params: Mapping[NoiseType, Params] | None = None,
    log: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True),
    tiles_from: Path | None = None,
    knob_max: Mapping[NoiseType, float] | None = None,
) -> dict:
    """Calibrate, generate and pack every (type, level, realisation); returns the calibration table.

    A (type, level) whose target is unreachable is recorded in the table with
    an ``error`` field instead of aborting the run, so the other cells are
    still produced; ``table["failed"]`` lists them.
    """
    t0 = time.time()
    type_params = {t: dict(p) for t, p in (type_params or {}).items()}
    knob_max = dict(knob_max or {})
    with load_tiles(masks_dir, spec, workers, tiles_from=tiles_from) as tiles:
        d = boundary_d if boundary_d is not None else default_boundary_d(tiles.tile_shape)
        log(f"{spec.name}: {len(tiles.tile_ids)} tiles {tiles.tile_shape}, classes={spec.n_classes}, ignore={spec.ignore_index}, boundary d={d}px")
        clean_sha = clean_mask_sha(tiles.masks, dataset=spec.name, ignore_index=spec.ignore_index)
        table: dict = {
            "dataset": spec.name,
            "n_classes": spec.n_classes,
            "ignore_index": spec.ignore_index,
            "n_tiles": len(tiles.tile_ids),
            "tile_shape": list(tiles.tile_shape),
            "boundary_d_px": d,
            "targets": dict(targets),
            "tolerance": tol,
            "calibrated_on_noise_seed": calibrate_on,
            "realisations": list(realisations),
            "clean_mask_sha": clean_sha,
            "type_params": type_params,
            **({"tiles_from": str(tiles_from)} if tiles_from is not None else {}),
            **({"knob_max": knob_max} if knob_max else {}),
            "entries": [],
            "failed": [],
        }
        hash_entries: list[tuple[str, Path]] = []
        for noise_type in types:
            params = type_params.get(noise_type, {})
            for level in levels:
                target = targets[level]
                log(f"calibrating {noise_type} {level} -> {target}" + (f" params={params}" if params else ""))
                try:
                    bounds = (KNOB_BOUNDS[noise_type][0], float(knob_max[noise_type])) if noise_type in knob_max else None
                    cal = calibrate(tiles, noise_type, target, noise_seed=calibrate_on, tol=tol, params=params, log=log,
                                    bounds=bounds)
                    if not cal.converged:
                        raise CalibrationError(
                            f"{noise_type} {level}: best mIoU {cal.miou:.4f} not within ±{tol} of {target}"
                        )
                except CalibrationError as exc:
                    log(f"FAILED {noise_type} {level}: {exc}")
                    table["entries"].append({"type": noise_type, "level": level, "target": target, "error": str(exc)})
                    table["failed"].append({"type": noise_type, "level": level, "error": str(exc)})
                    continue
                entry = cal.to_dict()
                entry["level"] = level
                entry["knob_unit"] = "probability" if noise_type == "omission" else "px"
                entry["realisations"] = []
                for r in realisations:
                    stats, noisy = tiles.evaluate(noise_type, cal.knob, r, boundary_d=d, collect=True, params=params)
                    header = build_header(
                        noisy,
                        dataset=spec.name,
                        noise_type=noise_type,
                        level=level,
                        knob=cal.knob,
                        noise_seed=r,
                        clean_mask_sha=clean_sha,
                        ignore_index=spec.ignore_index,
                        params=params,
                    )
                    header, packed = pack_masks(noisy, header)
                    path, fsha, alias = publish_mask(write_npz(out_dir, header, packed), spec.name, noise_type, level, r)
                    hash_entries.append((fsha, alias))
                    rec = {
                        "noise_seed": r,
                        "miou": stats.miou,
                        "within_tolerance": abs(stats.miou - target) <= tol,
                        "per_class_iou": {str(k): v for k, v in stats.per_class_iou.items()},
                        "pixel_change_rate": stats.pixel_change_rate,
                        "boundary_miou": stats.boundary_miou,
                        "boundary_miou_drop": stats.boundary_miou_drop,
                        "mask_sha": header["mask_sha"],
                        "file": path.name,
                        "alias": alias.name,
                        "file_sha256": fsha,
                    }
                    entry["realisations"].append(rec)
                    flag = "" if rec["within_tolerance"] else f"  WARNING: outside ±{tol} of {target} (D-7 check)"
                    log(
                        f"  realisation {r}: mIoU={stats.miou:.4f} flip={stats.pixel_change_rate:.4f} "
                        f"bIoU drop={stats.boundary_miou_drop:.4f} -> {path.name}{flag}"
                    )
                first = entry["realisations"][0]
                entry.update(
                    {
                        "per_class_iou": first["per_class_iou"],
                        "pixel_change_rate": first["pixel_change_rate"],
                        "boundary_miou": first["boundary_miou"],
                        "boundary_miou_drop": first["boundary_miou_drop"],
                        "all_realisations_within_tolerance": all(x["within_tolerance"] for x in entry["realisations"]),
                    }
                )
                table["entries"].append(entry)
        # C21: boundary band width tied to the L2 boundary-noise displacement.
        l2_boundary = [e for e in table["entries"] if e["type"] == "boundary" and e["level"] == "L2" and "knob" in e]
        if l2_boundary:
            w = float(l2_boundary[0]["knob"])
            d_px = max(3, int(math.ceil(w)))
            table["c21"] = {
                "w_L2_px": w,
                "d_px": d_px,
                "d_m": d_px * spec.gsd_m if spec.gsd_m is not None else None,
                "d_2pct_px": d,
            }
        table["wall_s"] = time.time() - t0
    calibration_out.parent.mkdir(parents=True, exist_ok=True)
    calibration_out.write_text(json.dumps(table, indent=2, sort_keys=False) + "\n")
    append_hashes(hashes_path, hash_entries)
    log(f"wrote {calibration_out} and {len(hash_entries)} mask files in {table['wall_s']:.1f}s")
    if table["failed"]:
        log(f"{len(table['failed'])} cell(s) failed calibration: " + ", ".join(f"{x['type']} {x['level']}" for x in table["failed"]))
    return table


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m geocv.noise.calibrate", description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, help="burn_scars | flair2 | sen1floods11 | chesapeake | ... | <custom name>")
    p.add_argument("--masks-dir", required=True, type=Path,
                   help="directory of <tile_id>.npy masks (train+val), or a dataset YAML "
                        "(configs/datasets/<d>.yaml) to read the GB-2 train+validation masks in place")
    p.add_argument("--types", default="all", help="'all' (the four types) or a comma list of shift,coarse,boundary,omission "
                                                  "and the N18 variants shift_fixed,boundary_dilate")
    p.add_argument("--tiles-from", type=Path, default=None,
                   help="train/val list JSON restricting the tiles (e.g. configs/datasets/subsets/<d>_realcov.json)")
    p.add_argument("--knob-max", default=None,
                   help="upper knob bound per type instead of the default (min(KNOB_BOUNDS, half the tile)), "
                        "e.g. 'coarse=256'")
    p.add_argument("--levels", default="L1,L2")
    p.add_argument("--realisations", default="1-5", help="e.g. '1-5' or '1,2,6'")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "configs" / "masks", help="directory for <mask_sha>.npz files")
    p.add_argument("--calibration-out", type=Path, default=None, help="default configs/noise/calibration_<dataset>.json")
    p.add_argument("--hashes", type=Path, default=REPO_ROOT / "configs" / "hashes.txt")
    p.add_argument("--targets", default=None, help="e.g. 'L1=0.85,L2=0.70'")
    p.add_argument("--tol", type=float, default=DEFAULT_TOL)
    p.add_argument("--calibrate-on", type=int, default=1, help="noise_seed used for the bisection (D-7: realisation 1)")
    p.add_argument("--n-classes", type=int, default=None, help="required for a dataset without a preset")
    p.add_argument("--ignore-index", type=int, default=None, help="label value that never moves (burn_scars preset: 2)")
    p.add_argument("--no-ignore", action="store_true", help="the dataset has no ignore value")
    p.add_argument("--gsd-m", type=float, default=None, help="ground sampling distance in metres (for C21 d_m)")
    p.add_argument("--boundary-d", type=int, default=None, help="boundary band in px (default 2%% of the tile diagonal)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument(
        "--omission-classes-per-tile", type=int, default=1,
        help="classes whose objects may be missed per tile (multi-class only; 0 = all present); raise when L2 is unreachable",
    )
    p.add_argument(
        "--omission-class-weighting", choices=("objects", "pixels", "uniform"), default="objects",
        help="how the per-tile class is drawn: by number of objects (default), by pixel count, or uniformly",
    )
    return p


def type_params_from_args(args: argparse.Namespace) -> dict[NoiseType, dict]:
    omission = {}
    if args.omission_classes_per_tile != 1:
        omission["classes_per_tile"] = int(args.omission_classes_per_tile)
    if args.omission_class_weighting != "objects":
        omission["class_weighting"] = args.omission_class_weighting
    return {"omission": omission} if omission else {}


def spec_from_args(args: argparse.Namespace) -> DatasetSpec:
    preset = DATASET_PRESETS.get(args.dataset)
    n_classes = args.n_classes if args.n_classes is not None else (preset.n_classes if preset else None)
    if n_classes is None:
        raise SystemExit(f"--n-classes is required for dataset {args.dataset!r} (no preset)")
    if args.no_ignore:
        ignore: int | None = None
    elif args.ignore_index is not None:
        ignore = args.ignore_index
    elif preset is not None and preset.ignore_index is not None:
        ignore = preset.ignore_index
    else:
        raise SystemExit(f"--ignore-index (or --no-ignore) is required for dataset {args.dataset!r}")
    gsd = args.gsd_m if args.gsd_m is not None else (preset.gsd_m if preset else None)
    return DatasetSpec(args.dataset, n_classes, ignore, gsd)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = spec_from_args(args)
    types = list(NOISE_TYPES) if args.types == "all" else [t.strip() for t in args.types.split(",") if t.strip()]
    for t in types:
        if t not in ALL_TYPES:
            raise SystemExit(f"unknown noise type {t!r}")
    knob_max = {k.strip(): float(v) for k, v in (kv.split("=", 1) for kv in (args.knob_max or "").split(",") if kv.strip())}
    levels = [l.strip() for l in args.levels.split(",") if l.strip()]
    targets = parse_targets(args.targets)
    if "LR" in levels and "LR" not in targets:
        targets["LR"] = lr_target()   # N12 realistic level (configs/noise/lr_level.json)
    for l in levels:
        if l not in targets:
            raise SystemExit(f"no target for level {l!r}; pass --targets")
    calibration_out = args.calibration_out or REPO_ROOT / "configs" / "noise" / f"calibration_{spec.name}.json"
    table = run(
        spec=spec,
        masks_dir=args.masks_dir,
        types=types,
        levels=levels,
        realisations=parse_realisations(args.realisations),
        out_dir=args.out,
        calibration_out=calibration_out,
        hashes_path=args.hashes,
        targets=targets,
        tol=args.tol,
        calibrate_on=args.calibrate_on,
        boundary_d=args.boundary_d,
        workers=args.workers,
        type_params=type_params_from_args(args),
        tiles_from=args.tiles_from,
        knob_max=knob_max,
    )
    return 1 if table["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
