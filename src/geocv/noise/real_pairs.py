"""Real-noise label pairs: align the weak layer to the clean tiles, measure the pair, pack it as a mask file.

The extension datasets of blocks D1..D7 carry a second, product-
derived label on the same pixels: NLCD 30 m over 1 m imagery (Chesapeake D1, EnviroAtlas D4), s2cloudless over the
expert cloud masks (CloudSEN12 D2), MODIS IGBP over the 10 m DFC2020 labels (D3) and the Copernicus EMS polygons over
the expert re-annotation (Kuro Siwo D6). This module turns such a layer into the one artefact the harness already
knows how to train on, a packed mask file (``geocv.noise.pack``), so a REAL condition is a mask-file condition like
the four synthetic types: header ``type = <condition>``, ``level = REAL``, ``noise_seed = 0`` (one realisation, the
real labels have no seed), grid name ``masks/<dataset>_<condition>_REAL_r0.npz`` (``artefacts.mask_path`` of
configs/grid.yaml), the file sha appended to ``configs/hashes.txt`` for ``grid.py bind-masks`` and the pair metrics
written to ``configs/noise/real_<dataset>_<condition>.json`` (label mIoU, per-class IoU, flip rate, boundary mIoU
drop, confusion matrix and tile count).

    python -I -m geocv.noise.real_pairs build --dataset chesapeake --condition nlcd [--splits train,validation]
    python -I -m geocv.noise.real_pairs lr-level            # N12: configs/noise/lr_level.json from the measured pairs

``build`` reads the dataset YAML (``configs/datasets/<dataset>.yaml``) and the weak layer through the tile source
(``geocv.data.tiles.tiles_from_yaml(..., label_condition=<condition>)``: chip layouts ship ``<split>_<cond>.npy`` next
to the clean label) or, for the GEO-Bench-2 tortillas, through an aligned raster directory (``--weak-dir``: one
GeoTIFF per tile id, rasterised and reprojected onto the tile grid by :func:`align_raster` / :func:`rasterize`).

The alignment helpers are plain rasterio calls, kept here so every pair is built the same way: polygons are burnt
with ``rasterio.features.rasterize`` (all-touched off, value per geometry), rasters are moved onto the tile grid with
``rasterio.warp.reproject`` (nearest neighbour, categorical), and anything outside the layer becomes the ignore
value, which the pair metrics then skip (``AgreementStats`` excludes ignore pixels of the clean mask only, so a
tile whose weak layer is missing is dropped before scoring rather than counted as disagreement).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from geocv.artefacts import append_hashes
from geocv.noise.metrics import AgreementStats, default_boundary_d
from geocv.noise.pack import build_header, clean_mask_sha, file_sha256, pack_masks, write_npz

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_LEVEL = "REAL"
REAL_NOISE_SEED = 0
LR_LEVEL_FILE = REPO_ROOT / "configs" / "noise" / "lr_level.json"


# --------------------------------------------------------------------------- alignment


def rasterize(geoms: Iterable[tuple[Any, int]], transform: Any, shape: tuple[int, int], *, fill: int = 255,
              dtype: Any = np.uint8) -> np.ndarray:
    """Burn ``(geometry, value)`` pairs onto a grid (``rasterio.features.rasterize``, all_touched off)."""
    from rasterio import features

    geoms = list(geoms)
    if not geoms:
        return np.full(shape, fill, dtype)
    return features.rasterize(geoms, out_shape=shape, transform=transform, fill=fill, dtype=dtype, all_touched=False)


def align_raster(src: np.ndarray, src_transform: Any, src_crs: Any, dst_transform: Any, dst_crs: Any,
                 shape: tuple[int, int], *, nodata: int = 255) -> np.ndarray:
    """Move a categorical raster onto a tile grid (nearest neighbour); outside the source becomes ``nodata``."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    out = np.full(shape, nodata, src.dtype)
    reproject(src, out, src_transform=src_transform, src_crs=src_crs, dst_transform=dst_transform, dst_crs=dst_crs,
              src_nodata=nodata, dst_nodata=nodata, resampling=Resampling.nearest)
    return out


def remap(arr: np.ndarray, mapping: Mapping[int, int], ignore: int = 255) -> np.ndarray:
    """Map label codes through ``mapping``; codes not listed become ``ignore``."""
    lut = np.full(256, ignore, np.uint8)
    for k, v in mapping.items():
        lut[int(k)] = int(v)
    return lut[np.asarray(arr).astype(np.uint8)]


# --------------------------------------------------------------------------- pair metrics


@dataclass
class PairReport:
    dataset: str
    condition: str
    n_classes: int
    ignore_index: int
    n_tiles: int
    n_dropped: int
    label_miou: float
    per_class_iou: dict[int, float]
    flip_rate: float
    boundary_d_px: int
    boundary_miou_drop: float
    confusion: list[list[int]]

    def to_dict(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "condition": self.condition, "level": REAL_LEVEL, "noise_seed": REAL_NOISE_SEED,
                "n_classes": self.n_classes, "ignore_index": self.ignore_index, "n_tiles": self.n_tiles,
                "n_tiles_dropped": self.n_dropped, "label_miou": self.label_miou,
                "per_class_iou": {str(k): v for k, v in self.per_class_iou.items()}, "flip_rate": self.flip_rate,
                "boundary_d_px": self.boundary_d_px, "boundary_miou_drop": self.boundary_miou_drop,
                "confusion_matrix": self.confusion}


def measure_pair(pairs: Iterable[tuple[str, np.ndarray, np.ndarray | None]], *, dataset: str, condition: str,
                 n_classes: int, ignore_index: int, boundary_d: int | None = None,
                 collect: bool = True) -> tuple[PairReport, dict[str, np.ndarray]]:
    """Score ``(tile_id, clean, weak)`` pairs: label mIoU, per-class IoU, flip rate, boundary mIoU drop.

    A tile whose weak mask is None or entirely ignore is dropped (counted in ``n_dropped``). Weak pixels at the
    ignore value where the clean label is valid count as disagreement only if they are a class; ignore stays ignore
    (both labels agree that nothing is known there), so they are mapped to the clean value before scoring.
    """
    stats: AgreementStats | None = None
    masks: dict[str, np.ndarray] = {}
    dropped = 0
    d = boundary_d
    for tid, clean, weak in pairs:
        clean = np.asarray(clean).astype(np.int64)
        if weak is None:
            dropped += 1
            continue
        weak = np.asarray(weak).astype(np.int64)
        if weak.shape != clean.shape:
            raise ValueError(f"{tid}: weak {weak.shape} vs clean {clean.shape}")
        valid = clean != ignore_index
        if not (valid & (weak != ignore_index)).any():
            dropped += 1
            continue
        weak = np.where(weak == ignore_index, clean, weak)   # unknown in the weak layer: keep the clean value
        if d is None:
            d = default_boundary_d(clean.shape)
        if stats is None:
            stats = AgreementStats(n_classes, ignore_index, d)
        stats.add(clean, weak)
        if collect:
            masks[tid] = weak.astype(np.uint8)
    if stats is None:
        raise ValueError(f"{dataset}/{condition}: no tile carries a weak label")
    report = PairReport(dataset, condition, n_classes, ignore_index, stats.n_tiles, dropped, float(stats.miou),
                        stats.per_class_iou, float(stats.pixel_change_rate), int(d or 0), float(stats.boundary_miou_drop),
                        stats.cm.tolist())
    return report, masks


# --------------------------------------------------------------------------- packing


def grid_mask_name(dataset: str, condition: str) -> str:
    """Grid artefact name of the real pair (``artefacts.mask_path`` with level REAL, noise_seed 0)."""
    from geocv.config import mask_pattern

    return mask_pattern(REPO_ROOT).format(dataset=dataset, type=condition, level=REAL_LEVEL, noise_seed=REAL_NOISE_SEED)


def write_real_pair(masks: Mapping[str, np.ndarray], clean_masks: Mapping[str, np.ndarray], report: PairReport, *,
                    out_dir: Path, hashes_path: Path | None, report_path: Path | None,
                    source: str = "") -> tuple[Path, str]:
    """Pack the weak masks as ``<out_dir>/<payload sha>.npz`` plus the grid-named symlink, append the hashes line and
    write the report JSON. Returns (path, file sha256)."""
    if set(masks) != set(clean_masks):
        raise ValueError("weak and clean tile sets differ")
    csha = clean_mask_sha(dict(clean_masks), dataset=report.dataset, ignore_index=report.ignore_index)
    header = build_header(dict(masks), dataset=report.dataset, noise_type=report.condition, level=REAL_LEVEL, knob=None,
                          noise_seed=REAL_NOISE_SEED, clean_mask_sha=csha, ignore_index=report.ignore_index,
                          params={"source": source, "label_miou": report.label_miou, "flip_rate": report.flip_rate})
    header, packed = pack_masks(dict(masks), header)
    path = write_npz(out_dir, header, packed)
    rel = grid_mask_name(report.dataset, report.condition)
    # Name the file after its sha256 like the calibrator (geocv.noise.calibrate.publish_mask): the server serves
    # masks/<file sha>.npz and the agent fetches by that sha (the payload-sha name made every REAL mask a 404).
    sha = file_sha256(path)
    final = path.with_name(f"{sha}.npz")
    if final != path:
        os.replace(path, final)
        path = final
    link = out_dir / Path(rel).name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(path.name)
    if hashes_path is not None:
        append_hashes(hashes_path, [(sha, link)])
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        doc = report.to_dict() | {"mask_sha": header["mask_sha"], "file_sha256": sha, "file": path.name,
                                  "grid_name": rel, "clean_mask_sha": csha}
        report_path.write_text(json.dumps(doc, indent=2) + "\n")
    return path, sha


# --------------------------------------------------------------------------- dataset access


def iter_pairs_from_yaml(ds_y: dict, condition: str, splits: Sequence[str] = ("train", "validation"),
                         weak_dir: Path | None = None, weak_remap: Mapping[int, int] | None = None,
                         ignore: int = 255) -> Iterator[tuple[str, np.ndarray, np.ndarray | None]]:
    """``(tile_id, clean, weak)`` over the splits of a dataset YAML (same ids the noise generator and the datamodule
    use, incl. the fixed ``subsets.train_val`` list). Chip sources serve the weak layer themselves; a ``weak_dir``
    (``<tile_id>.tif`` per tile, already on the tile grid, or ``<tile_id>.npy``) serves it for the tortilla datasets."""
    from geocv.data.subsets import read_train_val_split
    from geocv.data.tiles import tiles_from_yaml

    keep: dict[str, set[str] | None] = {s: None for s in splits}
    tv = (ds_y.get("subsets") or {}).get("train_val")
    if tv:
        tr, va = read_train_val_split(Path(str(tv)) if Path(str(tv)).is_absolute() else REPO_ROOT / str(tv))
        keep = {"train": set(tr), "validation": set(va)}
        splits = ("train",) if "validation" in splits else tuple(splits)   # FLAIR-2 style: val ids live in the train split
    for split in splits:
        tiles = tiles_from_yaml(ds_y, split, label_condition=condition if weak_dir is None else "clean")
        for i, tid in enumerate(tiles.tile_ids):
            if tv and tid not in (keep.get("train") or set()) | (keep.get("validation") or set()):
                continue
            if keep.get(split) is not None and not tv and tid not in keep[split]:
                continue
            _, clean, weak = tiles[i]
            clean = clean.numpy() if hasattr(clean, "numpy") else np.asarray(clean)
            if weak_dir is not None:
                weak = _read_weak(weak_dir, tid, ignore)
                if weak is not None and weak_remap is not None:
                    weak = remap(weak, weak_remap, ignore)
            elif weak is not None and hasattr(weak, "numpy"):
                weak = weak.numpy()
            yield tid, clean, weak


def _read_weak(weak_dir: Path, tid: str, ignore: int) -> np.ndarray | None:
    npy = weak_dir / f"{tid}.npy"
    if npy.is_file():
        return np.load(npy, allow_pickle=False)
    tif = weak_dir / f"{tid}.tif"
    if tif.is_file():
        import rasterio

        with rasterio.open(tif) as f:
            arr = f.read(1)
            nd = f.nodata
        if nd is not None:
            arr = np.where(arr == nd, ignore, arr)
        return arr
    return None


def build(dataset: str, condition: str, *, splits: Sequence[str] = ("train", "validation"), out_dir: Path | None = None,
          hashes_path: Path | None = None, report_path: Path | None = None, weak_dir: Path | None = None,
          weak_remap: Mapping[int, int] | None = None, repo_root: Path = REPO_ROOT, source: str = "") -> PairReport:
    """Measure and pack the real pair of ``dataset`` / ``condition`` from the dataset YAML."""
    from geocv.config import REAL_LABELS, load_yaml

    if condition not in REAL_LABELS or dataset not in REAL_LABELS[condition]:
        raise ValueError(f"condition {condition!r} is not a real-pair condition of {dataset} (geocv.config.REAL_LABELS)")
    ds_y = load_yaml(repo_root / "configs" / "datasets" / f"{dataset}.yaml")
    ignore = int(ds_y["ignore_index"])
    pairs = list(iter_pairs_from_yaml(ds_y, condition, splits, weak_dir, weak_remap, ignore))
    report, masks = measure_pair(pairs, dataset=dataset, condition=condition, n_classes=int(ds_y["num_classes"]),
                                 ignore_index=ignore, boundary_d=None)
    clean = {tid: np.asarray(c).astype(np.uint8) for tid, c, w in pairs if tid in masks}
    out_dir = out_dir or repo_root / "configs" / "masks"
    report_path = report_path or repo_root / "configs" / "noise" / f"real_{dataset}_{condition}.json"
    hashes_path = repo_root / "configs" / "hashes.txt" if hashes_path is None else hashes_path
    write_real_pair(masks, clean, report, out_dir=out_dir, hashes_path=hashes_path, report_path=report_path,
                    source=source or str(ds_y.get("real_sources", {}).get(condition, "")))
    return report


# --------------------------------------------------------------------------- N12 level LR


def lr_level(reports: Iterable[Mapping[str, Any]], *, otsu_miou: float | None = 0.691) -> dict[str, Any]:
    """The realistic level target of N12: the median label mIoU of the measured real pairs (S1 Otsu included when
    given), with every input listed. Written to configs/noise/lr_level.json by ``lr-level``."""
    vals = []
    inputs = []
    for r in reports:
        vals.append(float(r["label_miou"]))
        inputs.append({"dataset": r["dataset"], "condition": r["condition"], "label_miou": float(r["label_miou"]),
                       "flip_rate": float(r.get("flip_rate", float("nan")))})
    if otsu_miou is not None:
        vals.append(float(otsu_miou))
        inputs.append({"dataset": "sen1floods11", "condition": "otsu", "label_miou": float(otsu_miou), "flip_rate": 0.079})
    if not vals:
        raise ValueError("no real pair measured yet")
    return {"level": "LR", "rule": "median label mIoU of the measured real pairs", "target_miou": round(statistics.median(vals), 4),
            "n_pairs": len(vals), "inputs": inputs}


def cmd_lr_level(repo_root: Path = REPO_ROOT, out: Path | None = None, include_otsu: bool = True) -> dict[str, Any]:
    reports = [json.loads(p.read_text()) for p in sorted((repo_root / "configs" / "noise").glob("real_*.json"))]
    doc = lr_level(reports, otsu_miou=0.691 if include_otsu else None)
    out = out or LR_LEVEL_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -I -m geocv.noise.real_pairs", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="measure and pack one real pair")
    b.add_argument("--dataset", required=True)
    b.add_argument("--condition", required=True)
    b.add_argument("--splits", default="train,validation")
    b.add_argument("--out", type=Path, default=None, help="mask directory (default configs/masks)")
    b.add_argument("--hashes", type=Path, default=None, help="default configs/hashes.txt")
    b.add_argument("--report", type=Path, default=None, help="default configs/noise/real_<dataset>_<condition>.json")
    b.add_argument("--weak-dir", type=Path, default=None, help="aligned weak rasters <tile_id>.tif|.npy (tortilla datasets)")
    b.add_argument("--weak-remap", default=None, help="JSON object code->class applied to --weak-dir rasters")
    b.add_argument("--source", default="", help="provenance string recorded in the mask header")
    s = sub.add_parser("lr-level", help="write configs/noise/lr_level.json from configs/noise/real_*.json")
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--no-otsu", action="store_true", help="leave the S1 Otsu pair out of the median")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "build":
        remap_map = {int(k): int(v) for k, v in json.loads(a.weak_remap).items()} if a.weak_remap else None
        r = build(a.dataset, a.condition, splits=tuple(x.strip() for x in a.splits.split(",") if x.strip()),
                  out_dir=a.out, hashes_path=a.hashes, report_path=a.report, weak_dir=a.weak_dir, weak_remap=remap_map,
                  source=a.source)
        print(json.dumps({k: v for k, v in r.to_dict().items() if k != "confusion_matrix"}, indent=1))
        return 0
    doc = cmd_lr_level(out=a.out, include_otsu=not a.no_otsu)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
