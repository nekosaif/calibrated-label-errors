"""CloudSEN12 real-noise layer (block D2): the s2cloudless mask of the CloudSEN12+ release as the weak label of the
GEO-Bench-2 CloudSEN12 tiles, one ``<tile_id>.npy`` per tile for ``geocv.noise.real_pairs build --weak-dir``.

Source. CloudSEN12+ v1.1.2 (Aybar et al. 2022, Sci. Data 9:782; Aybar et al. 2024, Data in Brief 56:110852), TACO
release ``hf:tacofoundation/cloudsen12`` pinned at revision ``f9490f7de11b4f387f72ef800e73ccbb754711de``, licence CC0
1.0. The algorithmic masks are in the ``extra`` part (``cloudsen12-extra.000{0,1,2}.part.taco``, 42 GB). Every
sample there is a nested tortilla of twelve GeoTIFFs; the one read here is ``cloudmask_s2cloudless``, the Sentinel Hub
s2cloudless cloud *probability* from the GEE ``COPERNICUS/S2_CLOUD_PROBABILITY`` collection, uint8 percent 0..100,
"collected without applying neither a threshold nor dilation" (Aybar et al. 2022, section "Cloud detection
algorithms"). Nothing is downloaded whole. Per tile three HTTP range reads fetch the sample's 18-byte tortilla header,
its parquet footer and the s2cloudless GeoTIFF (about 0.1 MB). The verbatim GeoTIFF bytes are kept in ``--src-dir`` so
another threshold can be derived offline. A response that is not a 206 of the requested length is refused before its
body is read.

Tile ids. The GEO-Bench-2 tortilla keeps the release's sample id unchanged (``tortilla:id`` =
``ROI_<5-digit roi>__<S2 product stamp>``, with the same ``roi_id`` and ``s2_id`` columns). The tiles written are the
train + validation ids that ``real_pairs.iter_pairs_from_yaml`` scores: the fixed 1,000 / 250 subset
``configs/datasets/cloudsen12_subset_1000_250.json`` (both lists come from the GB-2 train split). All 1,250 are in the
release as ``label_type = high`` with ``real_proj_shape = 509``.

Grid and alignment. The release stores the 509 x 509 patches padded with zeros to 512 x 512. The pad is the last 3
rows and the last 3 columns (README: "left and bottom"; on the data it is bottom and right). GB-2 ships the same
512 x 512 arrays, and ``GeoBenchTiles(..., tile_size=512)`` returns them unchanged (``fit_tile`` is a no-op at 512).
The GB-2 clean label therefore carries class 0 on the pad, not 255. Every tile is checked before it is written:
the s2cloudless GeoTIFF's CRS, affine transform and shape must equal the GB-2 tortilla's ``stac:crs``,
``stac:geotransform`` and ``stac:raster_shape`` for the same id, and ``roi_id`` / ``s2_id`` must agree. Before any tile
is written, ``--verify-expert N`` streams the release's own expert label (``target`` of the ``l1c`` part) for N seeded
tiles and requires >= 99.9 % pixel agreement with the GB-2 clean label. The result goes to ``<out>/alignment.json``.

Threshold. CloudSEN12's benchmark (repo cloudsen12/figures, figure10/utils.R ``s2cloudless_cloudmask``) binarises
this layer with ``S2PixelCloudDetector.get_mask_from_prob(prob / 100)`` on the 509 x 509 patch, using the s2cloudless
<= 1.6 defaults of the time: ``threshold=0.4``, ``average_over=1`` (mean over a radius-1 disk, the 5-pixel plus;
``scipy.ndimage.convolve`` with mode reflect), then ``prob > 0.4`` and ``dilation_size=1`` (dilation by the same disk).
:func:`s2cloudless_cloud` reproduces that call bit for bit, in float64 like s2cloudless, so a plus-mean of exactly
40 % comes out as 0.4000000000000001 and counts as cloud. ``--average-over 0 --dilation-size 0`` gives the plain
``prob > 40 %`` mask.

Mapping (Aybar et al. 2022, Table 5, s2cloudless column): cloud -> 1 thick_cloud, not cloud -> 0 clear. These are the
class indices of the GB-2 loader and ``configs/datasets/cloudsen12.yaml``: 0 clear, 1 thick_cloud, 2 thin_cloud,
3 cloud_shadow, no remap. s2cloudless cannot express thin cloud or shadow, so whatever it says there (cloud or clear)
is kept, never set to ignore. 255 marks only pixels without source data: the 3 px pad and any probability above
100 (none occur). Inside the 509 window, none of the 1,250 GB-2 images holds the 65535 no-data value, and AOT/WVP are
non-zero everywhere. Five tiles have pixels where all twelve spectral bands are 0 (20 to 6,596 px, 9,679 px in all).
The expert label and the s2cloudless layer both give a value there, so those pixels keep the s2cloudless value and are
not masked.

    python -I -m geocv.data.cloudsen12_real --out ~/data/geocv_raw/cloudsen12_real/s2cloudless [--limit N]
        [--workers 8] [--verify-expert 25] [--threshold 0.4 --average-over 1 --dilation-size 1]

The run resumes: tiles whose ``.npy`` exists are skipped, and tiles whose source GeoTIFF is cached are derived without
network. ``<out>/meta.json`` records the parameters, counts and bytes streamed. A resume into a directory built with
other parameters is refused.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urljoin

import numpy as np

LOG = logging.getLogger("geocv.data.cloudsen12_real")

HF_REPO = "tacofoundation/cloudsen12"
HF_REVISION = "f9490f7de11b4f387f72ef800e73ccbb754711de"   # v1.1.2 as of 2025-01-05 (dataset_info sha)
EXTRA_PARTS = tuple(f"cloudsen12-extra.{i:04d}.part.taco" for i in range(3))
L1C_PARTS = tuple(f"cloudsen12-l1c.{i:04d}.part.taco" for i in range(5))
LAYER = "cloudmask_s2cloudless"
EXPERT_LAYER = "target"
GB2_FILE = "geobench_cloudsen12.tortilla"
LICENCE = "CC0-1.0"

IGNORE = 255
CLEAR, THICK_CLOUD = 0, 1                  # configs/datasets/cloudsen12.yaml class_names[0], [1]
REAL_SIZE, TILE_SIZE = 509, 512
THRESHOLD, AVERAGE_OVER, DILATION_SIZE = 0.4, 1, 1
MIN_EXPERT_AGREEMENT = 0.999
DEFAULT_OUT = Path.home() / "data" / "geocv_raw" / "cloudsen12_real" / "s2cloudless"
REPO_ROOT = Path(__file__).resolve().parents[3]

ReadFn = Callable[[str, int, int], bytes]   # (part file, byte offset, length) -> bytes


# --------------------------------------------------------------------------- s2cloudless -> weak label


def disk(radius: int) -> np.ndarray:
    """``skimage.morphology.disk(radius)``: 1 where ``x**2 + y**2 <= radius**2``."""
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


def s2cloudless_cloud(prob_pct: np.ndarray, threshold: float = THRESHOLD, average_over: int = AVERAGE_OVER,
                      dilation_size: int = DILATION_SIZE) -> np.ndarray:
    """Boolean cloud mask of ``S2PixelCloudDetector(threshold, average_over=..., dilation_size=...)
    .get_mask_from_prob(prob_pct / 100)`` (s2cloudless <= 1.6: scipy convolve, mode reflect; disk dilation)."""
    from scipy import ndimage

    prob = np.asarray(prob_pct, dtype=np.float64) / 100.0
    if average_over:
        k = disk(average_over)
        prob = ndimage.convolve(prob, k / np.sum(k))           # mode="reflect", as s2cloudless <= 1.6
    cloud = (prob > threshold).astype(np.uint8)
    if dilation_size:
        cloud = ndimage.grey_dilation(cloud, footprint=disk(dilation_size))   # skimage.morphology.dilation
    return cloud.astype(bool)


def weak_label(prob_pct: np.ndarray, *, real_size: int = REAL_SIZE, tile_size: int = TILE_SIZE,
               threshold: float = THRESHOLD, average_over: int = AVERAGE_OVER,
               dilation_size: int = DILATION_SIZE) -> np.ndarray:
    """uint8 ``tile_size`` square weak label: thick_cloud where s2cloudless says cloud, clear elsewhere inside the
    ``real_size`` window, 255 on the pad and on probabilities above 100."""
    p = np.asarray(prob_pct)
    if p.shape != (tile_size, tile_size):
        raise ValueError(f"s2cloudless raster {p.shape}, expected {(tile_size, tile_size)}")
    win = p[:real_size, :real_size]
    invalid = win > 100
    cloud = s2cloudless_cloud(np.where(invalid, 0, win), threshold, average_over, dilation_size)
    out = np.full((tile_size, tile_size), IGNORE, np.uint8)
    lab = np.where(cloud, THICK_CLOUD, CLEAR).astype(np.uint8)
    lab[invalid] = IGNORE
    out[:real_size, :real_size] = lab
    return out


# --------------------------------------------------------------------------- alignment


def check_alignment(src_crs: Any, src_transform: Any, src_shape: Sequence[int], ref_crs: Any,
                    ref_geotransform: Sequence[float], ref_shape: Sequence[int]) -> list[str]:
    """Problems (empty when aligned) between a GeoTIFF's grid and the GB-2 tile's STAC grid (GDAL geotransform)."""
    from rasterio.crs import CRS

    problems = []
    if CRS.from_user_input(src_crs) != CRS.from_user_input(ref_crs):
        problems.append(f"crs {src_crs} != {ref_crs}")
    src_gt = np.asarray(src_transform.to_gdal() if hasattr(src_transform, "to_gdal") else src_transform, float)
    if src_gt.shape != (6,) or not np.allclose(src_gt, np.asarray(ref_geotransform, float), rtol=0, atol=1e-6):
        problems.append(f"geotransform {src_gt.tolist()} != {list(map(float, ref_geotransform))}")
    if tuple(int(s) for s in src_shape) != tuple(int(s) for s in ref_shape):
        problems.append(f"shape {tuple(src_shape)} != {tuple(ref_shape)}")
    return problems


def label_agreement(a: np.ndarray, b: np.ndarray, window: int = REAL_SIZE) -> float:
    """Pixel agreement of two label rasters over the top-left ``window`` square (the unpadded patch)."""
    a, b = np.asarray(a)[:window, :window], np.asarray(b)[:window, :window]
    if a.shape != b.shape:
        raise ValueError(f"label shapes {a.shape} vs {b.shape}")
    return float((a == b).mean())


# --------------------------------------------------------------------------- tortilla range access


def parse_header(head: bytes) -> tuple[int, int]:
    """(footer offset relative to the tortilla start, footer length) from the 18-byte TACO/tortilla header."""
    if len(head) < 18 or head[:2] not in (b"#y", b"WX"):
        raise ValueError(f"not a tortilla/TACO header: {head[:2]!r}")
    return int.from_bytes(head[2:10], "little"), int.from_bytes(head[10:18], "little")


def read_footer(read: ReadFn, part: str, offset: int = 0):
    """Metadata table of the tortilla starting at ``offset`` of ``part``; ``tortilla:offset`` made absolute."""
    import pyarrow.parquet as pq

    fo, fl = parse_header(read(part, offset, 18))
    df = pq.read_table(io.BytesIO(read(part, offset + fo, fl))).to_pandas()
    df["tortilla:offset"] = df["tortilla:offset"].astype(np.int64) + int(offset)
    return df


def read_item(read: ReadFn, part: str, sample_offset: int, name: str) -> bytes:
    """Bytes of the item ``name`` inside the nested sample tortilla at ``sample_offset``."""
    inner = read_footer(read, part, sample_offset)
    hit = inner[inner["tortilla:id"] == name]
    if len(hit) != 1:
        raise KeyError(f"{name!r} not in sample at {part}@{sample_offset} (items {inner['tortilla:id'].tolist()})")
    return read(part, int(hit["tortilla:offset"].iloc[0]), int(hit["tortilla:length"].iloc[0]))


def decode_geotiff(data: bytes) -> tuple[np.ndarray, Any, Any]:
    """(band 1, crs, affine transform) of an in-memory GeoTIFF."""
    from rasterio.io import MemoryFile

    with MemoryFile(data) as mf, mf.open() as f:
        return f.read(1), f.crs, f.transform


class RangeReader:
    """HTTP range reads of the release's part files (thread-safe; counts the bytes received).

    The Hub ``resolve`` URL is turned into its signed CDN URL once per part (redirects are cached for 20 minutes and
    re-resolved on 401/403/410), so a run issues three CDN range requests per tile and only a few Hub calls.
    """

    def __init__(self, repo: str = HF_REPO, revision: str = HF_REVISION, token: str | None = None,
                 retries: int = 6, timeout: float = 60.0, ttl: float = 1200.0) -> None:
        self.base = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
        self.token, self.retries, self.timeout, self.ttl = token, retries, timeout, ttl
        self.bytes = 0
        self.requests = 0
        self._lock = threading.Lock()
        self._local = threading.local()
        self._resolved: dict[str, tuple[str, float]] = {}

    def _session(self):
        import requests

        s = getattr(self._local, "s", None)
        if s is None:
            s = self._local.s = requests.Session()
        return s

    def _resolve(self, part: str, force: bool = False) -> str:
        with self._lock:
            hit = self._resolved.get(part)
            if hit and not force and time.time() - hit[1] < self.ttl:
                return hit[0]
        url = self.base + part
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = self._session().head(url, allow_redirects=False, headers=headers, timeout=self.timeout)
        loc = urljoin(url, r.headers["Location"]) if r.is_redirect and "Location" in r.headers else url
        if r.status_code >= 400:
            r.raise_for_status()
        with self._lock:
            self._resolved[part] = (loc, time.time())
            self.requests += 1
        return loc

    def __call__(self, part: str, offset: int, length: int) -> bytes:
        if length <= 0:
            raise ValueError(f"range length {length}")
        last: Exception | None = None
        force = False
        for attempt in range(self.retries):
            try:
                url = self._resolve(part, force=force)
                with self._session().get(url, headers={"Range": f"bytes={offset}-{offset + length - 1}"},
                                         stream=True, timeout=self.timeout) as r:
                    if r.status_code == 206:
                        buf = bytearray()
                        for chunk in r.iter_content(chunk_size=1 << 16):
                            buf += chunk
                            if len(buf) > length:
                                break
                        data = bytes(buf)
                        if len(data) != length:
                            raise IOError(f"{part}@{offset}: got {len(data)} of {length} bytes")
                        with self._lock:
                            self.bytes += len(data)
                            self.requests += 1
                        return data
                    if r.status_code == 200:   # range ignored: never read a whole part
                        raise RuntimeError(f"{part}: server ignored the Range header (200); refusing the full body")
                    force = r.status_code in (401, 403, 410)
                    raise IOError(f"{part}@{offset}+{length}: HTTP {r.status_code}")
            except RuntimeError:
                raise
            except Exception as e:  # noqa: BLE001 - network errors: retry with backoff
                last = e
                time.sleep(min(30.0, 1.5 * 2 ** attempt))
        raise IOError(f"{part}@{offset}+{length}: giving up after {self.retries} attempts: {last}")


# --------------------------------------------------------------------------- indexes


def load_release_index(read: ReadFn, parts: Sequence[str]):
    """Top-level metadata of the release parts (one row per sample) with a ``part`` column, indexed by id."""
    import pandas as pd

    keep = ["tortilla:id", "tortilla:offset", "tortilla:length", "stac:crs", "stac:geotransform", "stac:raster_shape",
            "roi_id", "s2_id", "label_type", "real_proj_shape"]
    frames = []
    for part in parts:
        df = read_footer(read, part)
        df = df[[c for c in keep if c in df.columns]].copy()
        df["part"] = part
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if out["tortilla:id"].duplicated().any():
        raise ValueError("release sample ids are not unique across parts")
    return out.set_index("tortilla:id", drop=False)


def load_gb2_index(root: Path):
    """(metadata indexed by sample id with the row position as ``row``, tacoreader frame) of the local GB-2 tortilla."""
    import pandas as pd
    import tacoreader

    taco = tacoreader.load(str(Path(root) / GB2_FILE))
    meta = pd.DataFrame({c: list(taco[c]) for c in ("tortilla:id", "tortilla:data_split", "stac:crs", "stac:geotransform",
                                                     "stac:raster_shape", "roi_id", "s2_id", "real_proj_shape")})
    meta["row"] = np.arange(len(meta))
    return meta.set_index("tortilla:id", drop=False), taco


def needed_ids(ds_y: Mapping[str, Any], repo_root: Path = REPO_ROOT, gb2=None) -> list[str]:
    """Tile ids of the real pair: the ``subsets.train_val`` lists (train then val), else every GB-2 train + validation
    id (the ids ``real_pairs.iter_pairs_from_yaml`` scores for the default splits)."""
    from geocv.data.subsets import read_train_val_split

    tv = (ds_y.get("subsets") or {}).get("train_val")
    if tv:
        p = Path(str(tv))
        tr, va = read_train_val_split(p if p.is_absolute() else repo_root / p)
        return list(tr) + list(va)
    if gb2 is None:
        raise ValueError("no subsets.train_val in the dataset YAML and no GB-2 index to list train/validation ids")
    return [t for t, s in zip(gb2["tortilla:id"], gb2["tortilla:data_split"]) if s in ("train", "validation")]


def gb2_clean_label(gb2, taco, tid: str) -> np.ndarray:
    """The GB-2 clean label of ``tid`` as the loader returns it (raw ``target``, no remap; 512 px needs no fitting)."""
    import rasterio

    inner = taco.read(int(gb2.loc[tid, "row"]))
    sub = inner[inner["tortilla:id"] == "target"]["internal:subfile"].iloc[0]
    with rasterio.open(sub) as f:
        return f.read(1)


# --------------------------------------------------------------------------- per tile


@dataclass(frozen=True)
class Params:
    threshold: float = THRESHOLD
    average_over: int = AVERAGE_OVER
    dilation_size: int = DILATION_SIZE


def atomic_write(path: Path, data: bytes | np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        if isinstance(data, np.ndarray):
            np.save(f, data, allow_pickle=False)
        else:
            f.write(data)
    os.replace(tmp, path)


def process_tile(tid: str, gb2_row: Mapping[str, Any], rel_row: Mapping[str, Any] | None, read: ReadFn | None,
                 out_dir: Path, src_dir: Path | None, params: Params) -> dict[str, Any]:
    """Fetch (or reuse) the s2cloudless GeoTIFF of ``tid``, check it against the GB-2 grid, write ``<tid>.npy``."""
    src_path = src_dir / f"{tid}.tif" if src_dir is not None else None
    fetched = 0
    if src_path is not None and src_path.is_file():
        data = src_path.read_bytes()
    else:
        if rel_row is None or read is None:
            return {"id": tid, "status": "missing", "reason": "not in the release index"}
        for k in ("roi_id", "s2_id"):
            if str(rel_row[k]) != str(gb2_row[k]):
                return {"id": tid, "status": "misaligned", "reason": f"{k} {rel_row[k]} != {gb2_row[k]}"}
        data = read_item(read, str(rel_row["part"]), int(rel_row["tortilla:offset"]), LAYER)
        fetched = len(data)
        if src_path is not None:
            atomic_write(src_path, data)
    prob, crs, transform = decode_geotiff(data)
    problems = check_alignment(crs, transform, prob.shape, gb2_row["stac:crs"], gb2_row["stac:geotransform"],
                               gb2_row["stac:raster_shape"])
    if problems:
        return {"id": tid, "status": "misaligned", "reason": "; ".join(problems)}
    real = int(gb2_row.get("real_proj_shape", REAL_SIZE) or REAL_SIZE)
    lab = weak_label(prob, real_size=real, tile_size=prob.shape[0], **asdict(params))
    atomic_write(out_dir / f"{tid}.npy", lab)
    valid = lab != IGNORE
    return {"id": tid, "status": "written", "tif_bytes": fetched, "cloud_frac": float((lab[valid] == THICK_CLOUD).mean())}


def verify_expert(read: ReadFn, gb2, taco, ids: Sequence[str], n: int, seed: int = 0) -> dict[str, Any]:
    """Stream the release's expert label for ``n`` seeded ids and compare with the GB-2 clean label."""
    idx = load_release_index(read, L1C_PARTS)
    rng = np.random.default_rng(seed)
    pick = [ids[i] for i in sorted(rng.choice(len(ids), size=min(n, len(ids)), replace=False))]
    rows = []
    for tid in pick:
        r = idx.loc[tid]
        expert, crs, transform = decode_geotiff(read_item(read, str(r["part"]), int(r["tortilla:offset"]), EXPERT_LAYER))
        g = gb2.loc[tid]
        clean = gb2_clean_label(gb2, taco, tid)
        rows.append({"id": tid, "agreement_509": label_agreement(expert, clean),
                     "agreement_512": label_agreement(expert, clean, window=TILE_SIZE),
                     "agreement_shift1_509": float((expert[1:REAL_SIZE, :REAL_SIZE] == clean[:REAL_SIZE - 1, :REAL_SIZE]).mean()),
                     "grid_problems": check_alignment(crs, transform, expert.shape, g["stac:crs"], g["stac:geotransform"],
                                                      g["stac:raster_shape"])})
    agree = [r["agreement_509"] for r in rows]
    ok = bool(rows) and min(agree) >= MIN_EXPERT_AGREEMENT and not any(r["grid_problems"] for r in rows)
    return {"n": len(rows), "seed": seed, "min_agreement_509": min(agree) if agree else None,
            "mean_agreement_509": float(np.mean(agree)) if agree else None,
            "mean_agreement_shift1_509": float(np.mean([r["agreement_shift1_509"] for r in rows])) if rows else None,
            "threshold": MIN_EXPERT_AGREEMENT, "passed": ok, "tiles": rows}


# --------------------------------------------------------------------------- driver


def run(out_dir: Path, *, src_dir: Path | None, gb2_root: Path, limit: int | None = None, workers: int = 8,
        verify_n: int = 25, params: Params = Params(), overwrite: bool = False, token: str | None = None,
        repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    from geocv.config import load_yaml

    ds_y = load_yaml(repo_root / "configs" / "datasets" / "cloudsen12.yaml")
    names = [str(c) for c in ds_y["class_names"]]
    if names[CLEAR] != "clear" or names[THICK_CLOUD] != "thick_cloud":
        raise ValueError(f"cloudsen12.yaml class_names {names} do not put clear at {CLEAR}, thick_cloud at {THICK_CLOUD}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if src_dir is not None:
        src_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    prev_doc = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if prev_doc and not overwrite:
        prev = prev_doc.get("params")
        if prev is not None and prev != asdict(params):
            raise SystemExit(f"{out_dir} was built with {prev}, not {asdict(params)}; use another --out or --overwrite")

    gb2, taco = load_gb2_index(gb2_root)
    ids = needed_ids(ds_y, repo_root, gb2)
    absent = [t for t in ids if t not in gb2.index]
    if absent:
        raise ValueError(f"{len(absent)} subset ids are not in the GB-2 tortilla, e.g. {absent[:3]}")
    all_ids = list(ids)
    if limit is not None:
        ids = ids[:limit]
    todo = [t for t in ids if overwrite or not (out_dir / f"{t}.npy").is_file()]
    need_net = [t for t in todo if src_dir is None or not (src_dir / f"{t}.tif").is_file()]
    LOG.info("%d tiles requested, %d already written, %d to build (%d need the network)", len(ids), len(ids) - len(todo),
             len(todo), len(need_net))

    align_path = out_dir / "alignment.json"
    prev_align = json.loads(align_path.read_text()) if align_path.is_file() else {}
    n_verify = min(verify_n, len(all_ids))
    redo_align = bool(verify_n) and not (prev_align.get("passed") and int(prev_align.get("n", 0)) >= n_verify)
    reader = RangeReader(token=token) if (need_net or redo_align) else None
    if redo_align:   # seeded sample of the whole subset, independent of --limit
        LOG.info("verifying alignment on %d tiles: release expert label vs GB-2 clean label", n_verify)
        rep = verify_expert(reader, gb2, taco, all_ids, n_verify)
        align_path.write_text(json.dumps(rep, indent=1) + "\n")
        LOG.info("expert agreement over the 509 px window: min %.6f mean %.6f (1 px shift: %.4f)",
                 rep["min_agreement_509"], rep["mean_agreement_509"], rep["mean_agreement_shift1_509"])
        if not rep["passed"]:
            raise SystemExit(f"alignment check failed (see {align_path}); nothing written")

    rel = load_release_index(reader, EXTRA_PARTS) if need_net else None
    results: list[dict[str, Any]] = []
    t0, last = time.time(), 0.0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(process_tile, t, gb2.loc[t], (rel.loc[t] if rel is not None and t in rel.index else None),
                          reader, out_dir, src_dir, params): t for t in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - recorded, the run goes on
                res = {"id": t, "status": "error", "reason": f"{type(e).__name__}: {e}"}
            if res["status"] != "written":
                LOG.warning("%s: %s (%s)", t, res["status"], res.get("reason"))
            results.append(res)
            now = time.time()
            if k == len(futs) or now - last > 20:
                last = now
                rate = k / max(now - t0, 1e-9)
                LOG.info("%d/%d tiles (%.1f/s, ETA %.0f s), %.1f MB streamed in %d requests", k, len(futs), rate,
                         (len(futs) - k) / max(rate, 1e-9), (reader.bytes if reader else 0) / 1e6,
                         reader.requests if reader else 0)

    present = sum((out_dir / f"{t}.npy").is_file() for t in ids)
    status = {s: sum(r["status"] == s for r in results) for s in ("written", "missing", "misaligned", "error")}
    cf = [r["cloud_frac"] for r in results if "cloud_frac" in r]
    doc = {"source": f"hf:{HF_REPO}@{HF_REVISION} {list(EXTRA_PARTS)} item {LAYER}", "licence": LICENCE,
           "gb2_tortilla": str(Path(gb2_root) / GB2_FILE), "params": asdict(params),
           "rule": "S2PixelCloudDetector(threshold, average_over, dilation_size).get_mask_from_prob(prob/100) on the "
                   "509 px window (s2cloudless<=1.6 defaults, CloudSEN12 figure10/utils.R)",
           "mapping": {"cloud": THICK_CLOUD, "not_cloud": CLEAR, "no_data": IGNORE}, "pad_rows_cols": [REAL_SIZE, TILE_SIZE],
           "n_requested": len(ids), "n_present": present, "n_missing": len(ids) - present, "this_run": status,
           "mean_cloud_frac_this_run": float(np.mean(cf)) if cf else None,
           "bytes_streamed_this_run": reader.bytes if reader else 0, "requests_this_run": reader.requests if reader else 0,
           "bytes_streamed_total": int(prev_doc.get("bytes_streamed_total", prev_doc.get("bytes_streamed_this_run", 0)))
                                   + (reader.bytes if reader else 0),
           "failed": [r for r in results if r["status"] != "written"][:50]}
    meta_path.write_text(json.dumps(doc, indent=1) + "\n")
    LOG.info("done: %d/%d present, this run %s, %.2f MB streamed", present, len(ids), status, doc["bytes_streamed_this_run"] / 1e6)
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -I -m geocv.data.cloudsen12_real", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="weak-label directory (<tile_id>.npy)")
    ap.add_argument("--src-dir", type=Path, default=None,
                    help="cache of the verbatim s2cloudless GeoTIFFs (default <out>/../s2cloudless_src; 'none' disables)")
    ap.add_argument("--gb2-root", type=Path, default=None, help="dir holding geobench_cloudsen12.tortilla "
                    "(default $GEOCV_DATA/cloudsen12)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tiles of the subset (train then val)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-expert", type=int, default=25, help="tiles for the expert-label alignment check (0: skip)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--average-over", type=int, default=AVERAGE_OVER)
    ap.add_argument("--dilation-size", type=int, default=DILATION_SIZE)
    ap.add_argument("--overwrite", action="store_true", help="rebuild existing .npy files")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from geocv.config import data_root

    out = a.out.expanduser()
    if a.src_dir is None:
        src: Path | None = out.parent / "s2cloudless_src"
    else:
        src = None if str(a.src_dir).lower() == "none" else a.src_dir.expanduser()
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:  # noqa: BLE001 - public dataset, the token only raises the rate limit
        token = None
    doc = run(out, src_dir=src, gb2_root=(a.gb2_root or data_root() / "cloudsen12").expanduser(), limit=a.limit,
              workers=a.workers, verify_n=a.verify_expert, params=Params(a.threshold, a.average_over, a.dilation_size),
              overwrite=a.overwrite, token=token)
    return 0 if doc["n_missing"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
