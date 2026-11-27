"""Kuro Siwo real label noise (block D6, condition ``cems``): the Copernicus EMS rapid-mapping flood delineation of
each GB-2 Kuro Siwo tile, rasterised onto the tile grid as the weak label of the real pair.

Pair. Clean = the Kuro Siwo expert label as GB-2 ships it (``geocv.data.tiles.GeoBenchTiles("kuro_siwo")``: 0 no
water, 1 permanent water, 2 flood, 255 ignore; the tortilla stores the original Kuro Siwo coding 0 no water,
1 permanent water, 2 flood, 3 no data, which GB-2 shifts to 1/2/3/0 and the repo maps back to 0/1/2/255). Weak = the
CEMS rapid-mapping vector product of the same activation and AOI, which the Kuro Siwo annotators took as their starting
point and refined (Bountos et al., NeurIPS 2024 D&B). Output: one ``<out>/<tile_id>.npy`` per tile, uint8, the tile's
H x W (224 x 224), same class indices as the clean label, 255 = ignore; read by
``python -I -m geocv.noise.real_pairs build --dataset kuro_siwo --condition cems --weak-dir <out>``.

    python -I -m geocv.data.kuro_siwo_real --out ~/data/geocv_raw/kuro_siwo_real/cems [--limit N] [--verify]

Sources
  * GB-2 tortilla ``<GEOCV_DATA>/kuro_siwo/geobench_kuro_siwo.tortilla``: per sample ``stac:crs`` (EPSG:3857 for every
    sample), ``stac:geotransform`` (GDAL order, 10 m), ``stac:raster_shape``, ``actid`` (the EMSR number, or a Kuro
    Siwo internal id 1111xxx), ``aoiid`` (the CEMS AOI number) and ``flood_date``. The geotransform equals the
    embedded GeoTIFFs' own transform. Verified: the Kuro Siwo expert polygons
    (github.com/Orion-AI-Lab/KuroSiwo-annotations) rasterised on these grids reproduce the GB-2 clean mask at
    99.96-100 % pixel accuracy, and all 1,250 tiles of the 1000/250 subset coincide with a Kuro Siwo grid cell
    (same actid, aoiid and bounds) of ``pickle/KuroV2_grid_dict*.gz`` in github.com/Orion-AI-Lab/KuroSiwo.
  * Kuro Siwo repository (``--kurosiwo``, ``git clone --depth 1`` of github.com/Orion-AI-Lab/KuroSiwo): the grid
    pickles give each tile's post-event Sentinel-1 acquisition date (``sources.MS1.source_date``), the date the
    product selection below aims at. The GB-2 ``stac:time_start`` holds only the event reference date. Kuro Siwo's
    README: "The Kuro Siwo dataset is released under the CC BY license" (the code repository's LICENSE file is MIT).
  * CEMS rapid mapping (``--vectors``): the activation page https://mapping.emergency.copernicus.eu/activations/EMSR<n>/
    (the former rapidmapping.emergency.copernicus.eu and emergency.copernicus.eu URLs redirect there) lists every
    product per AOI with its delivery time and a public vector package (no login) at
    https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR<n>/<product>_vector.zip. Pages are
    cached under ``<vectors>/_pages/``, packages under ``<vectors>/EMSR<n>/``; layers are read inside the zip
    (GDAL /vsizip/), nothing is extracted. Three package generations are handled: 2015 (``*_area_of_interest``,
    ``*_crisis_information_poly`` with a per-polygon ``src_date``, ``*_hydrography_poly``), 2016-2019
    (``*_area_of_interest_a``, ``*_observed_event_a``, ``*_hydrography_a``, ``*_sensor_metadata_a``, ``*_source``) and
    2020 on (``*_areaOfInterestA``, ``*_observedEventA``, ``*_hydrographyA``, ``*_imageFootprintA``, ``*_source``).
  * CEMS licence, quoted from https://mapping.emergency.copernicus.eu/about/citation-guidelines/: "Under
    Copernicus and Commission Delegated Regulations [Regulation (EU) No 377/2014 and Commission Delegated Regulation
    (EU) No 1159/2013] the information produced by the Copernicus Emergency Management Service shall be made available
    to the public on a full, open and free-of-charge basis." Terms and conditions (last modified 07/06/2023): users
    are granted free access "for the following purposes ...: (a) reproduction; (b) distribution; (c) communication
    to the public; (d) adaptation, modification and combination with other data and information", and "Where the
    user communicates to the public or distributes data of the CEMS On-Demand Mapping, he/she shall inform the
    recipients of the source of that data". Package metadata credit: "(c) European Union"; the attribution to print
    is "Copernicus Emergency Management Service (c) European Union".

Tiles. Exactly the ids ``geocv.noise.real_pairs.iter_pairs_from_yaml`` scores: with ``subsets.train_val`` in
configs/datasets/kuro_siwo.yaml, the train and val ids of kuro_siwo_subset_1000_250.json, all drawn from the GB-2
``train`` split. A tile whose ``actid`` is a Kuro Siwo internal event id (>= 1,000,000: events Kuro Siwo annotated
without a CEMS activation) gets no weak raster and is listed as dropped; so does a tile no CEMS product covers.

Product selection (per tile). Candidates are the products of the tile's activation whose AOI number equals the tile's
``aoiid``: delineation products (titles "Delineation ...": overview, detail, map, product, monitoring), or, only when
the AOI has no delineation product, grading products. Reference (pre-event) and First Estimate products are never
used. Each flood polygon is dated by the post-event image it cites (``dmg_src_id`` -> ``source.src_id`` ->
``src_date``; in the 2015 packages its own ``src_date``; dates before 2000 are null sentinels, 1899-12-30); a
product's post-event dates are the dates its flood polygons carry (all its post-event images when none is cited).
Among the candidates that cover the tile the tile takes the one with a post-event date closest to the tile's Kuro
Siwo post-event date; ties go to the larger tile coverage, then to the later delivery (the later monitoring or
version). A product without any valid date is used only when no dated candidate covers the tile.
Monitoring products are multi-temporal: they repeat the polygons of earlier images next to the new delineation (e.g.
EMSR147 AOI02 Monit01: the 182 polygons of 7 Dec plus 333 of 10 Dec). The selected product is therefore read at one
date, the one closest to the tile's post-event date: only the flood polygons of that date are burnt (undated
polygons are kept), and when the package has image footprints (2016 on: ``sensor_metadata_a`` / ``imageFootprintA``
with ``or_src_id``) the label is limited to the footprints of that date's post-event images, everything outside
-> 255. Coverage = AOI within that footprint, minus not-analysed areas. On the 1000/250 subset this changes 67 of
the 389 tiles whose product mixes dates; over all 480 tiles the flood IoU against the expert label is 0.760 burning
every date and 0.808 read at one date (no tile changes product).

Measured (1000/250 subset): 480 tiles written from 19 activations / 39 products, every one at a 0-day gap
to the Kuro Siwo post-event date; 770 dropped (Kuro Siwo internal events 1111004/5/6/9/10/11, no CEMS activation;
nearby activations EMSR229/424/629/631/199/478 reach at most ~150 of them, the Pakistan event's 482 tiles ~1 %).
Pair (``real_pairs.build``): label mIoU 0.893, IoU 0.989 / 0.883 / 0.808, flip rate 1.06 %; the shift scan of
``--verify`` peaks at zero shift (water IoU 0.850 vs 0.844 at 1 px, 0.808 at 3 px).

Mapping (repo class indices). Inside the product's area of interest: no water (0); hydrography area features
(lakes, rivers, river-bank areas, reservoirs, open water, ...) -> permanent water (1), except islands (BA030) and
"land subject to inundation" / marsh-type features, which stay land; observed-event flood polygons (event type
"5-Flood" / subtype "EM009 - Flood" / coded ``fcsubtype`` 9; never "Flood trace" or "Not Analysed") -> flood (2).
Where a flood polygon and a permanent-water polygon overlap, permanent water wins (CEMS delineates the flood relative to the normal water
extent of its reference hydrography). Not-analysed areas (image footprint / crisis layer entries "Not Analysed ...")
and everything outside the AOI (or the selected date's footprint) -> 255. Hydrography lines (narrow rivers) carry no area and are not burnt. Polygons
are burnt with ``geocv.noise.real_pairs.rasterize`` (all_touched off) after reprojection to the tile CRS.

Resumable: a tile with a record in ``<out>/_cems_tiles.jsonl`` (and, if written, its ``.npy``) is skipped
(``--force`` rebuilds all); downloads and rasters go through ``.part`` files. Packed by ``real_pairs.build``, the
255 pixels of a weak raster take the clean value (``measure_pair``), so they carry no noise. ``--verify`` scores the written rasters against the clean label (confusion,
per-class IoU, and an integer-pixel shift scan that must peak at zero shift) into ``<out>/_cems_verify.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

LOG = logging.getLogger("geocv.kuro_siwo_real")

PORTAL = "https://mapping.emergency.copernicus.eu/activations/EMSR{n}/"
KUROSIWO_GIT = "https://github.com/Orion-AI-Lab/KuroSiwo"
KUROSIWO_PICKLES = ("pickle/KuroV2_grid_dict.gz", "pickle/KuroV2_grid_dict_test_0_100.gz")
TORTILLA = "geobench_kuro_siwo.tortilla"
USER_AGENT = "geocv-kuro-siwo-real/1.0 (research; label-noise benchmark)"
DEFAULT_RAW = Path.home() / "data" / "geocv_raw" / "kuro_siwo_real"

NO_WATER, PERMANENT_WATER, FLOOD, IGNORE = 0, 1, 2, 255
KURO_INTERNAL_MIN = 1_000_000          # actid >= this: Kuro Siwo internal event (1111xxx), no CEMS activation cited
# Raw tortilla mask (original Kuro Siwo coding) -> repo classes; GB-2 adds 1 and sends 3 (no data) to 0, the repo
# (geocv.data.tiles.GB2_LABEL_REMAP) maps 1/2/3 -> 0/1/2 and 0 -> 255, i.e. the same as this table on the raw codes.
RAW_TO_CLASS = {0: NO_WATER, 1: PERMANENT_WATER, 2: FLOOD}

# Hydrography area features that are NOT permanent water (DGIWG/FACC codes in obj_type / subtype).
NOT_WATER_HYDRO = ("BA030", "BH090", "BH095", "ED020", "ED010", "BH015")   # island, inundation land, wetland, swamp, marsh, bog
ISLAND_CODES = ("BA030",)
KIND_ORDER = {"DEL": 0, "GRA": 1}       # FEP and REF are never candidates


# --------------------------------------------------------------------------- tiles


@dataclass
class Tile:
    tile_id: str
    split: str
    row: int                      # row index in the tortilla dataframe (for the clean mask)
    actid: int
    aoi: int
    crs: str
    geotransform: tuple[float, ...]
    shape: tuple[int, int]
    flood_date: str
    post_date: str | None = None  # Kuro Siwo post-event (MS1) acquisition date, ISO

    @property
    def emsr(self) -> str | None:
        return None if self.actid >= KURO_INTERNAL_MIN else f"EMSR{self.actid}"

    def transform(self):
        from rasterio.transform import Affine

        g = self.geotransform
        return Affine(g[1], g[2], g[0], g[4], g[5], g[3])

    def bounds(self) -> tuple[float, float, float, float]:
        g, (h, w) = self.geotransform, self.shape
        xs, ys = (g[0], g[0] + g[1] * w), (g[3], g[3] + g[5] * h)
        return min(xs), min(ys), max(xs), max(ys)


def tortilla_path(ds_y: Mapping[str, Any]) -> Path:
    from geocv.config import data_root

    root = ds_y.get("root")
    root = str(data_root() / ds_y["name"]) if root is None else str(root).replace("${GEOCV_DATA}", str(data_root()))
    return Path(root).expanduser() / TORTILLA


def needed_tile_ids(ds_y: Mapping[str, Any], splits: Sequence[str] = ("train", "validation"),
                    repo_root: Path | None = None) -> dict[str, set[str] | None]:
    """{GB-2 split: ids or None (= all)} that ``real_pairs.iter_pairs_from_yaml`` scores for these splits."""
    from geocv.data.subsets import read_train_val_split
    from geocv.noise.real_pairs import REPO_ROOT

    repo_root = repo_root or REPO_ROOT
    tv = (ds_y.get("subsets") or {}).get("train_val")
    if tv:
        p = Path(str(tv)) if Path(str(tv)).is_absolute() else repo_root / str(tv)
        tr, va = read_train_val_split(p)
        return {"train": set(tr) | set(va)}        # FLAIR-2 style: both lists live in the GB-2 train split
    return {s: None for s in splits}


def load_tiles(ds_y: Mapping[str, Any], splits: Sequence[str] = ("train", "validation"),
               tortilla: Path | None = None) -> list[Tile]:
    """Tile records (georeferencing, activation, AOI) from the tortilla metadata, in tortilla order."""
    import tacoreader

    from geocv.data.tiles import SPLIT_ALIASES

    want = needed_tile_ids(ds_y, splits)
    df = tacoreader.load(str(tortilla or tortilla_path(ds_y)))
    cols = ["tortilla:id", "tortilla:data_split", "stac:crs", "stac:geotransform", "stac:raster_shape", "actid",
            "aoiid", "flood_date"]
    out: list[Tile] = []
    for i, r in enumerate(df[cols].itertuples(index=False, name=None)):
        tid, split, crs, gt, shape, act, aoi, fdate = r
        split = SPLIT_ALIASES.get(str(split), str(split))
        if split not in want:
            continue
        ids = want[split]
        if ids is not None and str(tid) not in ids:
            continue
        out.append(Tile(str(tid), split, i, int(act), int(aoi), str(crs), tuple(float(x) for x in gt),
                        (int(shape[0]), int(shape[1])), str(fdate)))
    for split, ids in want.items():
        got = {t.tile_id for t in out if t.split == split}
        if ids is not None and got != ids:
            raise ValueError(f"{len(ids - got)} subset ids missing from the tortilla split {split!r}")
    return out


def ensure_kurosiwo(path: Path) -> Path:
    if not (path / KUROSIWO_PICKLES[0]).is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        LOG.info("cloning %s into %s", KUROSIWO_GIT, path)
        subprocess.run(["git", "clone", "--depth", "1", KUROSIWO_GIT, str(path)], check=True)
    return path


class _DataOnlyUnpickler(pickle.Unpickler):
    """Unpickler that refuses every global (class or function): downloaded pickles may only hold built-in data."""

    def find_class(self, module: str, name: str):  # noqa: D102
        raise pickle.UnpicklingError(f"refusing global {module}.{name} in a downloaded pickle")


def kurosiwo_post_dates(repo: Path) -> dict[tuple[int, int, tuple[int, int, int, int]], str]:
    """(actid, aoiid, rounded bounds) -> post-event (MS1) date of every Kuro Siwo grid cell."""
    from shapely import wkt

    out: dict[tuple[int, int, tuple[int, int, int, int]], str] = {}
    for rel in KUROSIWO_PICKLES:
        p = repo / rel
        if not p.is_file():
            continue
        with gzip.open(p, "rb") as f:
            grid = _DataOnlyUnpickler(f).load()   # Kuro Siwo release file: plain dicts / lists / str / numbers only
        for v in grid.values():
            info = v["info"]
            b = tuple(int(round(x)) for x in wkt.loads(info["geom"]).bounds)
            out[(int(info["actid"]), int(info["aoiid"]), b)] = str(info["sources"]["MS1"]["source_date"])
    return out


def attach_post_dates(tiles: Iterable[Tile], dates: Mapping[tuple[int, int, tuple[int, int, int, int]], str]) -> int:
    """Set ``tile.post_date`` from the Kuro Siwo grid (exact cell match); returns the number matched."""
    n = 0
    for t in tiles:
        k = (t.actid, t.aoi, tuple(int(round(x)) for x in t.bounds()))
        if k in dates:
            t.post_date, n = dates[k], n + 1
    return n


# --------------------------------------------------------------------------- CEMS catalogue


@dataclass
class Product:
    emsr: str
    aoi: int
    aoi_name: str
    title: str
    kind: str                     # DEL | GRA | FEP | REF | OTHER
    delivery: str
    url: str
    post_dates: list[str] = field(default_factory=list)

    @property
    def zip_name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def product_kind(title: str) -> str:
    t = title.strip().lower()
    for prefix, kind in (("delineation", "DEL"), ("grading", "GRA"), ("first estimate", "FEP"), ("reference", "REF")):
        if t.startswith(prefix):
            return kind
    return "OTHER"


def parse_activation_page(html: str, emsr: str) -> list[Product]:
    """Products of one activation page of mapping.emergency.copernicus.eu (AOI tabs -> product cards)."""
    tabs = {k: re.sub(r"\s+", " ", v).strip()
            for k, v in re.findall(r'id="aoi-(\d+)-tab".*?>\s*([^<]+?)\s*</a>', html, flags=re.S)}
    out: list[Product] = []
    panes = re.split(r'<div class="tab-pane[^"]*"\s+id="aoi-(\d+)"', html)
    for k in range(1, len(panes), 2):
        label = tabs.get(panes[k], "")
        m = re.match(r"AOI\s*0*(\d+)\s*(.*)", label)
        if not m:
            continue
        aoi, name = int(m.group(1)), m.group(2).strip()
        for card in re.findall(r'<div class="card-body">(.*?)</ul>', panes[k + 1], flags=re.S):
            title = re.search(r'card-title">\s*([^<]+?)\s*</h5>', card)
            dl = re.search(r"Delivery:\s*([0-9:\- ]+)", card)
            vz = re.search(r'href="([^"]+?_vector\.zip)"', card)
            if not (title and vz):
                continue
            t = title.group(1).strip()
            out.append(Product(emsr, aoi, name, t, product_kind(t), dl.group(1).strip() if dl else "", vz.group(1)))
    return out


def http_get(url: str, dest: Path, *, retries: int = 4, timeout: int = 120) -> Path:
    """Download ``url`` to ``dest`` (via ``dest.part``); an existing ``dest`` is kept."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
                n_expect = int(r.headers.get("Content-Length") or 0)
                n = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
            if n_expect and n != n_expect:
                raise OSError(f"short read {n}/{n_expect} bytes")
            os.replace(part, dest)
            return dest
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            err = exc
            LOG.warning("GET %s failed (%s), attempt %d/%d", url, exc, attempt + 1, retries)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download {url}: {err}")


def activation_products(emsr: str, vectors: Path, *, offline: bool = False) -> list[Product]:
    page = vectors / "_pages" / f"{emsr}.html"
    if not page.is_file():
        if offline:
            raise FileNotFoundError(f"{page} not cached and --offline given")
        http_get(PORTAL.format(n=emsr[4:]), page)
    return parse_activation_page(page.read_text(errors="replace"), emsr)


def candidates(products: Iterable[Product], aoi: int) -> list[Product]:
    """Delineation products of the AOI, else its grading products (never REF / FEP)."""
    ps = [p for p in products if p.aoi == aoi and p.kind in KIND_ORDER]
    if not ps:
        return []
    best = min(KIND_ORDER[p.kind] for p in ps)
    return [p for p in ps if KIND_ORDER[p.kind] == best]


# --------------------------------------------------------------------------- vector package


MIN_DATE = dt.date(2000, 1, 1)           # older values are null sentinels (1899-12-30 in some 2015 packages)


def parse_date(v: Any) -> dt.date | None:
    d = _parse_date(v)
    return d if d is not None and d >= MIN_DATE else None


def _parse_date(v: Any) -> dt.date | None:
    if v is None:
        return None
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    if hasattr(v, "to_pydatetime"):
        try:
            return v.to_pydatetime().date()
        except (ValueError, TypeError):
            return None
    s = str(v).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y", "%Y-%m-%dT%H:%M:%S", "%Y%m%d"):
        try:
            return dt.datetime.strptime(s[:len(dt.datetime(2000, 1, 1).strftime(fmt))], fmt).date()
        except ValueError:
            continue
    return None


def _col(df, *names: str) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def _ints(v: Any) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", str(v))] if v is not None else []


def _codes(v: Any) -> str:
    return str(v or "").upper().replace(" ", "")


@dataclass
class Layers:
    """One product's geometry in the tile CRS: area of interest, not-analysed, water, islands, flood."""

    aoi: Any
    not_analysed: Any
    water: Any
    island: Any
    flood: Any
    post_dates: list[str]
    generation: str
    notes: dict[str, Any] = field(default_factory=dict)
    flood_dates: Any = None                 # ISO date per flood polygon ("" = undated), aligned with ``flood``
    footprints: dict[str, Any] = field(default_factory=dict)   # post-event date -> footprints of that date's images

    def at_date(self, date: str | None) -> "Layers":
        """The product as observed on one post-event date: only the flood polygons of that date (undated ones
        kept), and, when the package has image footprints for that date, nothing outside them (``observed``)."""
        if date is None or self.flood_dates is None:
            return self
        keep = (self.flood_dates == date) | (self.flood_dates == "")
        out = Layers(self.aoi, self.not_analysed, self.water, self.island, self.flood[keep], [date], self.generation,
                     dict(self.notes), self.flood_dates[keep], {date: self.footprints[date]} if date in
                     self.footprints else {})
        return out

    @property
    def observed(self) -> Any:
        """Footprint of the selected date when ``at_date`` narrowed the product to one date, else None."""
        return next(iter(self.footprints.values())) if len(self.post_dates) == 1 and self.footprints else None


def _member(names: Sequence[str], *suffixes: str) -> str | None:
    for suf in suffixes:
        hits = [n for n in names if n.lower().endswith(suf.lower())]
        if hits:
            return sorted(hits, key=len)[0]
    return None


def is_flood_feature(row: Mapping[str, Any]) -> bool:
    """Observed-event polygon that marks flood water (any generation)."""
    txt = " ".join(str(row.get(k) or "") for k in ("event_type", "obj_desc", "notation", "interpret", "subtype",
                                                    "obj_type")).lower()
    if "not analysed" in txt or "not analyzed" in txt:
        return False
    if "flood trace" in txt:
        return False
    if str(row.get("fcsubtype") or "").strip() in ("9", "9.0"):      # coded 2015 schema: subtype 9 = EM009 - Flood
        return True
    return "flood" in txt


def is_not_analysed(row: Mapping[str, Any]) -> bool:
    txt = " ".join(str(row.get(k) or "") for k in ("obj_type", "notation", "interpret", "subtype", "obj_desc")).lower()
    return "not analysed" in txt or "not analyzed" in txt


def hydro_class(row: Mapping[str, Any]) -> str:
    """'water' | 'island' | 'land' for one hydrography area feature."""
    code = _codes(row.get("obj_type") or row.get("subtype"))
    if any(code.startswith(c) for c in ISLAND_CODES):
        return "island"
    if any(code.startswith(c) for c in NOT_WATER_HYDRO):
        return "land"
    return "water"


def read_layers(zpath: Path, dst_crs: str) -> Layers:
    """Read the AOI, flood, hydrography, not-analysed and post-event dates of one CEMS vector package."""
    import geopandas as gpd

    names = zipfile.ZipFile(zpath).namelist()

    def rd(member: str | None):
        if member is None:
            return None
        g = gpd.read_file(f"/vsizip/{zpath}/{member}")
        if "geometry" in g and g.crs is not None:
            g = g[g.geometry.notna()]
            g = g.to_crs(dst_crs)
        return g

    aoi_m = _member(names, "_area_of_interest_a.shp", "_area_of_interest.shp") or \
        next((n for n in names if re.search(r"areaOfInterestA_r\d+_v\d+\.shp$", n)), None)
    flood_m = _member(names, "_observed_event_a.shp", "_crisis_information_poly.shp") or \
        next((n for n in names if re.search(r"observedEventA_r\d+_v\d+\.shp$", n)), None)
    hydro_m = _member(names, "_hydrography_a.shp", "_hydrography_poly.shp") or \
        next((n for n in names if re.search(r"hydrographyA_r\d+_v\d+\.shp$", n)), None)
    foot_m = _member(names, "_sensor_metadata_a.shp") or \
        next((n for n in names if re.search(r"imageFootprintA_r\d+_v\d+\.shp$", n)), None)
    src_m = _member(names, "_source.dbf") or next((n for n in names if re.search(r"_source_r\d+_v\d+\.dbf$", n)), None)
    if aoi_m is None or flood_m is None:
        raise ValueError(f"{zpath.name}: no area-of-interest or observed-event layer in {len(names)} members")
    generation = "2015" if flood_m.endswith("_crisis_information_poly.shp") else (
        "2016" if flood_m.endswith("_observed_event_a.shp") else "2020")

    aoi = rd(aoi_m)
    ev = rd(flood_m)
    hy = rd(hydro_m)
    fp = rd(foot_m)
    src = None
    if src_m is not None:                     # attribute table; never filter it on (absent) geometry
        import pyogrio

        src = pyogrio.read_dataframe(f"/vsizip/{zpath}/{src_m}", read_geometry=False)

    flood_rows = [r for r in ev.drop(columns="geometry").to_dict("records")]
    fmask = np.array([is_flood_feature(r) for r in flood_rows], bool) if len(ev) else np.zeros(0, bool)
    na_ev = np.array([is_not_analysed(r) for r in flood_rows], bool) if len(ev) else np.zeros(0, bool)
    flood = ev[fmask]
    na_parts = [ev[na_ev]]
    if fp is not None and len(fp):
        fpm = np.array([is_not_analysed(r) for r in fp.drop(columns="geometry").to_dict("records")], bool)
        na_parts.append(fp[fpm])
    water = island = None
    if hy is not None and len(hy):
        hc = np.array([hydro_class(r) for r in hy.drop(columns="geometry").to_dict("records")])
        water, island = hy[hc == "water"], hy[hc == "island"]

    # post-event dates: the images the flood polygons cite, else every post-event image of the package
    dates: set[dt.date] = set()
    poly_dates = [None] * len(flood)
    footprints: dict[str, Any] = {}
    if generation == "2015":
        c = _col(flood, "src_date")
        if c:
            poly_dates = [parse_date(v) for v in flood[c]]
            dates = {d for d in poly_dates if d}
    elif src is not None and len(src):
        cid, cdate, cphase = _col(src, "src_id"), _col(src, "src_date"), _col(src, "eventphase", "event_phase")
        post: dict[int, dt.date] = {}
        for r in src.to_dict("records"):
            if cphase and "post" not in str(r.get(cphase) or "").lower():
                continue
            d = parse_date(r.get(cdate)) if cdate else None
            if d and cid:
                for i in _ints(r.get(cid)):
                    post[i] = d
        cd = _col(flood, "dmg_src_id", "or_src_id")
        if cd:
            poly_dates = [next((post[i] for i in _ints(v) if i in post), None) for v in flood[cd]]
        cited = {d for d in poly_dates if d}
        dates = cited or set(post.values())
        cf = _col(fp, "or_src_id", "src_id") if fp is not None and len(fp) else None
        if cf:   # per-date footprint: the image footprints of that date's post-event sources (not-analysed rows excluded)
            rows = fp.drop(columns="geometry").to_dict("records")
            for d in dates:
                ids = {i for i, dd in post.items() if dd == d}
                sel = [k for k, r in enumerate(rows) if not is_not_analysed(r) and set(_ints(r.get(cf))) & ids]
                if sel:
                    footprints[d.isoformat()] = fp.iloc[sel]
    import pandas as pd

    na = pd.concat([g for g in na_parts if g is not None and len(g)], ignore_index=True) if any(
        g is not None and len(g) for g in na_parts) else None
    notes = {"n_flood": int(len(flood)), "n_water": int(0 if water is None else len(water)),
             "n_island": int(0 if island is None else len(island)), "n_not_analysed": int(0 if na is None else len(na)),
             "flood_layer": flood_m, "hydro_layer": hydro_m, "aoi_layer": aoi_m,
             "n_flood_by_date": {k: int(v) for k, v in pd.Series([d.isoformat() if d else "" for d in poly_dates],
                                                                  dtype=object).value_counts().items()},
             "footprint_dates": sorted(footprints)}
    fd = np.array([d.isoformat() if d else "" for d in poly_dates], dtype=object)
    return Layers(aoi, na, water, island, flood, sorted(d.isoformat() for d in dates), generation, notes, fd, footprints)


def _geoms(gdf, bbox: tuple[float, float, float, float]) -> list[Any]:
    if gdf is None or not len(gdf):
        return []
    idx = gdf.sindex.query(__import__("shapely").geometry.box(*bbox), predicate="intersects")
    return [g for g in gdf.geometry.iloc[idx] if g is not None and not g.is_empty]


def burn_tile(layers: Layers, transform: Any, shape: tuple[int, int],
              bbox: tuple[float, float, float, float]) -> np.ndarray:
    """The weak label of one tile from one product (rules in the module docstring)."""
    from geocv.noise.real_pairs import rasterize

    def mask(gdf) -> np.ndarray:
        return rasterize([(g, 1) for g in _geoms(gdf, bbox)], transform, shape, fill=0).astype(bool)

    obs = layers.observed
    return compose(mask(layers.aoi), mask(layers.not_analysed), mask(layers.water), mask(layers.island),
                   mask(layers.flood), None if obs is None else mask(obs))


def compose(inside: np.ndarray, not_analysed: np.ndarray, water: np.ndarray, island: np.ndarray,
            flood: np.ndarray, observed: np.ndarray | None = None) -> np.ndarray:
    """Combine the burnt layer masks: AOI -> no water, flood -> 2, water (minus islands) -> 1 over flood,
    not-analysed, outside the AOI and (when given) outside the selected image footprint -> 255."""
    out = np.full(inside.shape, IGNORE, np.uint8)
    out[inside] = NO_WATER
    out[inside & flood] = FLOOD
    out[inside & water & ~island] = PERMANENT_WATER
    out[not_analysed] = IGNORE
    if observed is not None:
        out[~observed] = IGNORE
    return out


def closest_date(dates: Sequence[str], target: str | None) -> str | None:
    """The date in ``dates`` closest to ``target`` (earlier one on a tie); None without dates or target."""
    if not dates or not target:
        return None
    t = dt.date.fromisoformat(target)
    return min(sorted(dates), key=lambda d: abs((dt.date.fromisoformat(d) - t).days))


def select_product(cands: Sequence[tuple[Product, float]], post_date: str | None) -> tuple[Product, float] | None:
    """Pick (product, coverage) for a tile: closest post-event date, then larger coverage, then later delivery."""
    live = [(p, c) for p, c in cands if c > 0]
    if not live:
        return None
    target = dt.date.fromisoformat(post_date) if post_date else None

    def gap(p: Product) -> float:
        if target is None or not p.post_dates:
            return float("inf") if target is not None else 0.0
        return min(abs((dt.date.fromisoformat(d) - target).days) for d in p.post_dates)

    live.sort(key=lambda pc: pc[0].delivery, reverse=True)        # later delivery first; sort is stable
    return min(live, key=lambda pc: (gap(pc[0]), -round(pc[1], 6)))


# --------------------------------------------------------------------------- driver


def _records(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[str(r["tile_id"])] = r
    return out


def run(out: Path, *, vectors: Path, kurosiwo: Path, limit: int | None = None, offline: bool = False,
        repo_root: Path | None = None, splits: Sequence[str] = ("train", "validation"),
        force: bool = False) -> dict[str, Any]:
    from geocv.config import load_yaml
    from geocv.noise.real_pairs import REPO_ROOT

    repo_root = repo_root or REPO_ROOT
    ds_y = load_yaml(repo_root / "configs" / "datasets" / "kuro_siwo.yaml")
    out.mkdir(parents=True, exist_ok=True)
    tiles = load_tiles(ds_y, splits)
    n_match = attach_post_dates(tiles, kurosiwo_post_dates(ensure_kurosiwo(kurosiwo)))
    LOG.info("%d tiles (%d matched to a Kuro Siwo grid cell / post-event date)", len(tiles), n_match)
    manifest = out / "_cems_tiles.jsonl"
    if force and manifest.is_file():       # rebuild every tile: keep the old records next to the new ones
        os.replace(manifest, out / "_cems_tiles.prev.jsonl")
        for npy in out.glob("*.npy"):
            npy.unlink()
    done = _records(manifest)
    todo = [t for t in tiles if not (t.tile_id in done and (done[t.tile_id]["status"] != "written"
                                                            or (out / f"{t.tile_id}.npy").is_file()))]
    n_left = len(todo)
    if limit is not None:
        todo = todo[:limit]
    LOG.info("%d tiles already recorded, %d left, %d to do now", len(tiles) - n_left, n_left, len(todo))

    from geocv.noise.real_pairs import rasterize

    catalogue: dict[str, list[Product]] = {}
    layers: dict[str, Layers] = {}
    unreadable: dict[str, str] = {}
    by_key: dict[tuple[str, int], list[Tile]] = {}
    with open(manifest, "a") as mf:
        for t in todo:
            if t.emsr is None:
                rec = {"tile_id": t.tile_id, "status": "dropped", "reason": "kuro_siwo_internal_event",
                       "actid": t.actid, "aoi": t.aoi}
                mf.write(json.dumps(rec) + "\n")
                continue
            by_key.setdefault((t.emsr, t.aoi), []).append(t)
        mf.flush()
        n_done = 0
        for (emsr, aoi), group in sorted(by_key.items()):
            if emsr not in catalogue:
                catalogue[emsr] = activation_products(emsr, vectors, offline=offline)
            cands = candidates(catalogue[emsr], aoi)
            if not cands:
                for t in group:
                    mf.write(json.dumps({"tile_id": t.tile_id, "status": "dropped", "reason": "no_cems_product_for_aoi",
                                         "emsr": emsr, "aoi": aoi}) + "\n")
                continue
            usable = []
            for p in cands:
                if p.zip_name not in layers and p.zip_name not in unreadable:
                    zp = vectors / emsr / p.zip_name
                    if not zp.is_file():
                        if offline:
                            raise FileNotFoundError(f"{zp} missing and --offline given")
                        LOG.info("downloading %s", p.zip_name)
                        http_get(p.url, zp)
                    try:
                        layers[p.zip_name] = read_layers(zp, group[0].crs)
                    except (ValueError, OSError, zipfile.BadZipFile) as exc:
                        LOG.warning("skipping unreadable package %s: %s", p.zip_name, exc)
                        unreadable[p.zip_name] = repr(exc)
                if p.zip_name in layers:
                    p.post_dates = layers[p.zip_name].post_dates
                    usable.append(p)
            cands = usable
            for t in group:
                tr, bb = t.transform(), t.bounds()
                scored = []
                for p in cands:   # coverage = analysed AOI within the footprint of the date the tile would use
                    L = layers[p.zip_name].at_date(closest_date(p.post_dates, t.post_date))
                    ins = rasterize([(g, 1) for g in _geoms(L.aoi, bb)], tr, t.shape, fill=0).astype(bool)
                    na = rasterize([(g, 1) for g in _geoms(L.not_analysed, bb)], tr, t.shape, fill=0).astype(bool)
                    if L.observed is not None:
                        ins &= rasterize([(g, 1) for g in _geoms(L.observed, bb)], tr, t.shape, fill=0).astype(bool)
                    scored.append((p, float((ins & ~na).mean())))
                pick = select_product(scored, t.post_date)
                if pick is None:
                    mf.write(json.dumps({"tile_id": t.tile_id, "status": "dropped", "reason": "outside_cems_aoi",
                                         "emsr": emsr, "aoi": aoi}) + "\n")
                    continue
                p, cov = pick
                use_date = closest_date(p.post_dates, t.post_date)
                L = layers[p.zip_name].at_date(use_date)
                weak = burn_tile(L, tr, t.shape, bb)
                tmp = out / f".{t.tile_id}.npy.part"
                with open(tmp, "wb") as f:                 # atomic: a crash never leaves a truncated raster
                    np.save(f, weak, allow_pickle=False)
                os.replace(tmp, out / f"{t.tile_id}.npy")
                gap = (min(abs((dt.date.fromisoformat(d) - dt.date.fromisoformat(t.post_date)).days)
                           for d in p.post_dates) if p.post_dates and t.post_date else None)
                rec = {"tile_id": t.tile_id, "status": "written", "emsr": emsr, "aoi": aoi, "product": p.zip_name,
                       "product_title": p.title, "product_post_dates": p.post_dates, "kuro_post_date": t.post_date,
                       "flood_date_used": use_date, "footprint_applied": L.observed is not None,
                       "gap_days": gap, "coverage": round(cov, 4), "n_candidates": len(cands),
                       "counts": {str(k): int(v) for k, v in zip(*np.unique(weak, return_counts=True))}}
                mf.write(json.dumps(rec) + "\n")
                n_done += 1
                if n_done % 50 == 0:
                    LOG.info("%d tiles written", n_done)
                    mf.flush()
    cat_path = out / "_cems_products.json"
    old = json.loads(cat_path.read_text()) if cat_path.is_file() else {}
    for emsr, ps in catalogue.items():
        old[emsr] = [asdict(p) | {"zip": p.zip_name, "generation": layers[p.zip_name].generation,
                                  "notes": layers[p.zip_name].notes} if p.zip_name in layers else
                     asdict(p) | ({"unreadable": unreadable[p.zip_name]} if p.zip_name in unreadable else {})
                     for p in ps]
    cat_path.write_text(json.dumps(old, indent=1) + "\n")
    return summarise(out, tiles)


def summarise(out: Path, tiles: Sequence[Tile]) -> dict[str, Any]:
    recs = _records(out / "_cems_tiles.jsonl")
    ids = {t.tile_id for t in tiles}
    recs = {k: v for k, v in recs.items() if k in ids}
    written = [r for r in recs.values() if r["status"] == "written"]
    dropped: dict[str, int] = {}
    for r in recs.values():
        if r["status"] == "dropped":
            dropped[r["reason"]] = dropped.get(r["reason"], 0) + 1
    return {"n_tiles": len(tiles), "n_recorded": len(recs), "n_written": len(written), "dropped": dropped,
            "activations": sorted({r["emsr"] for r in written}, key=lambda s: int(s[4:])),
            "products": sorted({r["product"] for r in written}),
            "mean_coverage": round(float(np.mean([r["coverage"] for r in written])), 4) if written else None,
            "gap_days": {str(k): sum(1 for r in written if r["gap_days"] == k)
                         for k in sorted({r["gap_days"] for r in written}, key=lambda x: (x is None, x))}}


# --------------------------------------------------------------------------- verification


_TORTILLA_CACHE: dict[str, Any] = {}


def clean_mask(tortilla: Path, row: int) -> np.ndarray:
    """The GB-2 clean label of one tile in repo classes, read from the raw tortilla mask (original coding)."""
    import rasterio
    import tacoreader

    key = str(tortilla)
    if key not in _TORTILLA_CACHE:
        _TORTILLA_CACHE[key] = tacoreader.load(key)
    with rasterio.open(_TORTILLA_CACHE[key].read(row).read(4)) as f:   # sample members: pre1, pre2, post, dem, mask
        raw = f.read(1)
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in RAW_TO_CLASS.items():
        lut[k] = v
    return lut[raw]


def verify(out: Path, *, max_shift: int = 6, n_loader_check: int = 4) -> dict[str, Any]:
    """Weak vs clean on the written tiles: confusion, IoU and an integer shift scan (peak must be at 0, 0)."""
    from geocv.config import load_yaml
    from geocv.noise.real_pairs import REPO_ROOT

    ds_y = load_yaml(REPO_ROOT / "configs" / "datasets" / "kuro_siwo.yaml")
    tortilla = tortilla_path(ds_y)
    tiles = {t.tile_id: t for t in load_tiles(ds_y)}
    recs = [r for r in _records(out / "_cems_tiles.jsonl").values() if r["status"] == "written" and r["tile_id"] in tiles]
    cm = np.zeros((3, 3), np.int64)
    shifts = [(dy, dx) for dy in range(-max_shift, max_shift + 1) for dx in range(-max_shift, max_shift + 1)]
    sh_agree = np.zeros(len(shifts)), np.zeros(len(shifts))
    sh_inter = np.zeros((len(shifts), 3)), np.zeros((len(shifts), 3))
    per_event: dict[str, np.ndarray] = {}
    pairs = []
    for r in recs:
        t = tiles[r["tile_id"]]
        weak = np.load(out / f"{t.tile_id}.npy")
        clean = clean_mask(tortilla, t.row)
        pairs.append((t, clean))
        v = (clean != IGNORE) & (weak != IGNORE)
        c = np.bincount(clean[v].astype(np.int64) * 3 + weak[v], minlength=9).reshape(3, 3)
        cm += c
        per_event[r["emsr"]] = per_event.get(r["emsr"], np.zeros((3, 3), np.int64)) + c
        m = max_shift
        cc, ww = clean[m:-m, m:-m], None
        for j, (dy, dx) in enumerate(shifts):
            ww = weak[m + dy:weak.shape[0] - m + dy, m + dx:weak.shape[1] - m + dx]
            vv = (cc != IGNORE) & (ww != IGNORE)
            sh_agree[0][j] += (cc[vv] == ww[vv]).sum()
            sh_agree[1][j] += vv.sum()
            for k in range(3):
                a, b = (cc == k) & vv, (ww == k) & vv
                sh_inter[0][j, k] += (a & b).sum()
                sh_inter[1][j, k] += (a | b).sum()

    def iou(m: np.ndarray) -> list[float]:
        return [float(m[k, k] / max(1, m[k].sum() + m[:, k].sum() - m[k, k])) for k in range(3)]

    water_iou = (sh_inter[0][:, 1:].sum(1) / np.maximum(sh_inter[1][:, 1:].sum(1), 1))
    best = int(np.argmax(water_iou))
    res = {"n_tiles": len(recs), "valid_px": int(cm.sum()), "pixel_acc": float(np.trace(cm) / max(cm.sum(), 1)),
           "iou": iou(cm), "miou": float(np.mean(iou(cm))), "confusion_rows_clean_cols_cems": cm.tolist(),
           "shift_scan": {"best_shift_dy_dx": list(shifts[best]), "water_iou_at_best": float(water_iou[best]),
                          "water_iou_at_0": float(water_iou[shifts.index((0, 0))]),
                          "acc_at_0": float(sh_agree[0][shifts.index((0, 0))] / max(sh_agree[1][shifts.index((0, 0))], 1)),
                          "water_iou_by_shift": {f"{dy},{dx}": round(float(water_iou[j]), 4)
                                                 for j, (dy, dx) in enumerate(shifts) if dy == 0 or dx == 0}},
           "per_event": {k: {"px": int(v.sum()), "acc": float(np.trace(v) / max(v.sum(), 1)), "iou": iou(v)}
                         for k, v in sorted(per_event.items(), key=lambda kv: int(kv[0][4:]))}}
    if n_loader_check and pairs:      # the clean mask read here must equal what the repo loader serves
        from geocv.data.tiles import GeoBenchTiles

        try:
            gb = GeoBenchTiles("kuro_siwo", tortilla.parent, "train", ["vv", "vh", "dem"], tile_size=224,
                               ignore_index=255)
            pos = {tid: i for i, tid in enumerate(gb.tile_ids)}
            same = []
            for t, clean in pairs[:n_loader_check]:
                _, m, _ = gb[pos[t.tile_id]]
                same.append(bool(np.array_equal(m.numpy().astype(np.uint8), clean)))
            res["loader_clean_equal"] = same
        except (TypeError, ValueError, OSError, KeyError) as exc:   # e.g. GB-2 constructor signature drift
            LOG.warning("repo loader check skipped: %r", exc)
            res["loader_clean_equal"] = f"loader failed: {exc!r}"
    (out / "_cems_verify.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -I -m geocv.data.kuro_siwo_real", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="weak-label dir, one <tile_id>.npy per tile")
    ap.add_argument("--vectors", type=Path, default=DEFAULT_RAW / "cems_vectors", help="CEMS page/package cache")
    ap.add_argument("--kurosiwo", type=Path, default=DEFAULT_RAW / "KuroSiwo", help="clone of Orion-AI-Lab/KuroSiwo")
    ap.add_argument("--limit", type=int, default=None, help="process at most N not-yet-recorded tiles")
    ap.add_argument("--offline", action="store_true", help="use cached pages and packages only")
    ap.add_argument("--force", action="store_true", help="rebuild every tile (old records -> _cems_tiles.prev.jsonl)")
    ap.add_argument("--verify", action="store_true", help="score the written rasters against the clean label")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    out = a.out.expanduser()
    s = run(out, vectors=a.vectors.expanduser(), kurosiwo=a.kurosiwo.expanduser(), limit=a.limit, offline=a.offline,
            force=a.force)
    print(json.dumps(s, indent=1))
    if a.verify:
        v = verify(out)
        print(json.dumps({k: v[k] for k in ("n_tiles", "valid_px", "pixel_acc", "iou", "miou", "shift_scan")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
