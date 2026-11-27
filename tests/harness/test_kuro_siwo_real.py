"""Kuro Siwo CEMS weak labels (geocv.data.kuro_siwo_real): catalogue parsing, product selection, the class mapping
and the rasterisation onto a tile grid, on synthetic geometry and synthetic CEMS packages (no network)."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")

from harness_helpers import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

import shapely.ops  # noqa: E402
from shapely.geometry import box  # noqa: E402

from geocv.data import kuro_siwo_real as K  # noqa: E402

# A 20 x 20 px tile at 10 m in EPSG:3857, upper-left corner (1000, 2000): x 1000..1200, y 1800..2000.
X0, Y0, PX, N = 1000.0, 2000.0, 10.0, 20
GT = (X0, PX, 0.0, Y0, 0.0, -PX)


def _tile(**kw) -> K.Tile:
    base = dict(tile_id="7", split="train", row=0, actid=147, aoi=2, crs="EPSG:3857", geotransform=GT, shape=(N, N),
                flood_date="2015-12-05 12:00:00")
    return K.Tile(**(base | kw))


def _px(col0: int, row0: int, col1: int, row1: int):
    """Box covering pixel columns col0..col1-1 and rows row0..row1-1 of the test tile."""
    return box(X0 + col0 * PX, Y0 - row1 * PX, X0 + col1 * PX, Y0 - row0 * PX)


def _gdf(geoms, crs="EPSG:3857", **cols):
    return gpd.GeoDataFrame(dict(cols), geometry=list(geoms), crs=crs)


# ----------------------------------------------------------------------------- tiles


def test_tile_grid_and_emsr():
    t = _tile()
    assert t.emsr == "EMSR147"
    assert _tile(actid=1111009).emsr is None          # Kuro Siwo internal event: no CEMS activation
    assert t.bounds() == (1000.0, 1800.0, 1200.0, 2000.0)
    tr = t.transform()
    assert (tr.a, tr.c, tr.e, tr.f) == (10.0, 1000.0, -10.0, 2000.0)


def test_attach_post_dates_matches_exact_cell():
    t, other = _tile(), _tile(tile_id="8", aoi=3)
    n = K.attach_post_dates([t, other], {(147, 2, (1000, 1800, 1200, 2000)): "2015-12-10"})
    assert n == 1 and t.post_date == "2015-12-10" and other.post_date is None


# ----------------------------------------------------------------------------- catalogue


PAGE = """
<ul class="nav" id="aoiTabs"><li><a class="nav-link" id="aoi-1-tab" data-bs-target="#aoi-1">
 AOI01 Carlisle </a></li><li><a class="nav-link" id="aoi-2-tab" data-bs-target="#aoi-2">AOI9 Monyo</a></li></ul>
<div class="tab-content" id="aoiTabContent">
<div class="tab-pane fade show active" id="aoi-1" role="tabpanel">
 <div class="card-body"><h5 class="card-title">Delineation Overview-Monit01</h5>
  <p class="card-text"><small>Delivery: 2015-12-10 13:44:26</small></p><ul>
  <li><a href="https://x/EMSR147/A_200dpi.pdf">pdf</a></li><li><a href="https://x/EMSR147/A_MONIT01_v1_vector.zip">z</a></li></ul>
 </div>
 <div class="card-body"><h5 class="card-title">Reference Overview</h5>
  <p class="card-text"><small>Delivery: 2015-12-06 01:00:00</small></p><ul><li><a href="https://x/EMSR147/R_v1_vector.zip">z</a></li></ul>
 </div>
</div>
<div class="tab-pane fade" id="aoi-2" role="tabpanel">
 <div class="card-body"><h5 class="card-title">Grading Map</h5>
  <p class="card-text"><small>Delivery: 2015-12-08 00:00:00</small></p><ul><li><a href="https://x/EMSR147/G_v2_vector.zip">z</a></li></ul>
 </div>
 <div class="card-body"><h5 class="card-title">First Estimate Product</h5>
  <p class="card-text"><small>Delivery: 2015-12-07 00:00:00</small></p><ul><li><a href="https://x/EMSR147/F_v1_vector.zip">z</a></li></ul>
 </div>
</div></div>
"""


def test_parse_activation_page_and_candidates():
    ps = K.parse_activation_page(PAGE, "EMSR147")
    assert [(p.aoi, p.aoi_name, p.kind, p.delivery, p.zip_name) for p in ps] == [
        (1, "Carlisle", "DEL", "2015-12-10 13:44:26", "A_MONIT01_v1_vector.zip"),
        (1, "Carlisle", "REF", "2015-12-06 01:00:00", "R_v1_vector.zip"),
        (9, "Monyo", "GRA", "2015-12-08 00:00:00", "G_v2_vector.zip"),
        (9, "Monyo", "FEP", "2015-12-07 00:00:00", "F_v1_vector.zip"),
    ]
    assert [p.kind for p in K.candidates(ps, 1)] == ["DEL"]          # reference products never qualify
    assert [p.kind for p in K.candidates(ps, 9)] == ["GRA"]          # grading only without a delineation; never FEP
    assert K.candidates(ps, 4) == []


def _prod(title, delivery, dates):
    return K.Product("EMSR1", 1, "x", title, "DEL", delivery, f"https://x/{title}_vector.zip", list(dates))


def test_select_product_rules():
    a = _prod("A", "2015-12-08 00:00:00", ["2015-12-07"])
    b = _prod("B", "2015-12-10 00:00:00", ["2015-12-10"])
    c = _prod("C", "2015-12-11 00:00:00", ["2015-12-09", "2015-12-13"])
    # closest post-event date wins, whatever the coverage or delivery
    assert K.select_product([(a, 1.0), (b, 0.3), (c, 1.0)], "2015-12-10")[0] is b
    # a product that does not cover the tile is never chosen; none covering -> None
    assert K.select_product([(a, 1.0), (b, 0.0)], "2015-12-10")[0] is a
    assert K.select_product([(a, 0.0), (b, 0.0)], "2015-12-10") is None
    # equal date gap (1 day each way): larger coverage, then later delivery
    assert K.select_product([(a, 0.5), (c, 0.9)], "2015-12-08")[0] is c
    a2 = _prod("A2", "2015-12-09 00:00:00", ["2015-12-07"])
    assert K.select_product([(a, 1.0), (a2, 1.0)], "2015-12-08")[0] is a2


# ----------------------------------------------------------------------------- mapping


def test_feature_rules():
    assert K.is_flood_feature({"event_type": "5-Flood", "obj_desc": "Riverine flood", "notation": "Flooded area"})
    assert K.is_flood_feature({"interpret": "Flooded Area", "subtype": "EM009 - Flood"})
    assert not K.is_flood_feature({"event_type": "5-Flood", "notation": "Flood trace"})
    assert not K.is_flood_feature({"interpret": "Not Analysed", "subtype": "EM009 - Flood"})
    assert K.is_flood_feature({"fcsubtype": 9, "intrp": "1"})                 # coded 2015 schema (EM009 = 9)
    assert not K.is_flood_feature({"fcsubtype": 3, "intrp": "1"})
    assert K.is_not_analysed({"obj_type": "Not Analysed - No data"})
    assert not K.is_not_analysed({"obj_type": "Image Footprint"})
    assert K.hydro_class({"obj_type": "BH080-Lake"}) == "water"
    assert K.hydro_class({"obj_type": "BH141-River Bank"}) == "water"   # OSM-style river area polygon
    import datetime as dt

    assert K.parse_date("11/03/2018") == dt.date(2018, 3, 11) and K.parse_date("2015-12-07") == dt.date(2015, 12, 7)
    assert K.parse_date("1899-12-30") is None and K.parse_date("Not Applicable") is None   # null sentinels
    assert K.hydro_class({"subtype": "BH140 - River"}) == "water"
    assert K.hydro_class({"obj_type": "BA030-Island"}) == "island"
    assert K.hydro_class({"obj_type": "BH090-Land Subject to Inundation"}) == "land"


def _layers():
    """AOI = columns 0..14; lake = cols 2..9 x rows 2..9 with an island at cols 4..5 x rows 4..5; flood = cols 8..12 x
    rows 0..11 (overlaps the lake at cols 8..9); flood polygon also over the island; not analysed = cols 0..1 x rows
    15..19; a flood polygon outside the AOI at cols 16..19."""
    aoi = _gdf([_px(0, 0, 15, 20)])
    water = _gdf([_px(2, 2, 10, 10)])
    island = _gdf([_px(4, 4, 6, 6)])
    flood = _gdf([_px(8, 0, 13, 12), _px(4, 4, 6, 6), _px(16, 0, 20, 20)])
    na = _gdf([_px(0, 15, 2, 20)])
    return K.Layers(aoi, na, water, island, flood, ["2015-12-10"], "2020")


def test_burn_tile_mapping():
    t = _tile()
    w = K.burn_tile(_layers(), t.transform(), t.shape, t.bounds())
    assert w.dtype == np.uint8 and w.shape == (N, N)
    assert set(np.unique(w)) <= {0, 1, 2, 255}
    assert (w[:, 15:] == 255).all()                         # outside the AOI -> ignore, even under a flood polygon
    assert (w[15:, 0:2] == 255).all()                       # not analysed -> ignore
    assert (w[2:10, 2:4] == 1).all() and (w[2:10, 6:8] == 1).all()     # lake -> permanent water
    assert (w[4:6, 4:6] == 2).all()                         # flooded island: island is land, flood shows
    assert (w[2:10, 8:10] == 1).all()                       # flood over the lake: permanent water wins
    assert (w[0:12, 10:13] == 2).all() and (w[0:2, 8:10] == 2).all()   # flood outside the lake
    assert (w[12:, 2:15] == 0).all() and w[0, 0] == 0       # rest of the AOI -> no water
    counts = dict(zip(*np.unique(w, return_counts=True)))
    assert counts[1] == 8 * 8 - 4 and counts[2] == 5 * 12 - 2 * 8 + 4


def test_compose_island_without_flood_is_land():
    z = np.zeros((4, 4), bool)
    inside = np.ones((4, 4), bool)
    water = z.copy(); water[:2] = True
    island = z.copy(); island[0, 0] = True
    out = K.compose(inside, z, water, island, z)
    assert out[0, 0] == 0 and out[0, 1] == 1 and out[3, 3] == 0


def test_burn_tile_reprojects_lonlat_geometry():
    """Geometry delivered in EPSG:4326 (as CEMS ships it) lands on the same pixels after to_crs(3857)."""
    t = _tile(geotransform=(1_113_194.9, 10.0, 0.0, 5_000_000.0, 0.0, -10.0))
    x0, y0 = 1_113_194.9, 5_000_000.0
    sq = box(x0 + 50, y0 - 150, x0 + 150, y0 - 50)          # cols 5..14, rows 5..14
    g = _gdf([sq]).to_crs(4326).to_crs(3857)
    aoi = _gdf([box(x0, y0 - 200, x0 + 200, y0)])
    L = K.Layers(aoi, None, None, None, g, [], "2020")
    w = K.burn_tile(L, t.transform(), t.shape, t.bounds())
    assert (w[5:15, 5:15] == 2).all() and (w == 2).sum() == 100


# ----------------------------------------------------------------------------- packages


def _shp(dirpath: Path, name: str, gdf) -> list[Path]:
    gdf.to_file(dirpath / f"{name}.shp")
    return sorted(dirpath.glob(f"{name}.*"))


def _zip(path: Path, files: list[Path]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for f in files:
            z.write(f, f.name)
    return path


def test_read_layers_2020_package(tmp_path):
    """areaOfInterestA / observedEventA / hydrographyA / imageFootprintA / source in EPSG:4326, as CEMS ships them."""
    d = tmp_path / "pkg"
    d.mkdir()
    p = "EMSR9_AOI01_DEL_PRODUCT"
    to4326 = lambda gs: [shapely.ops.transform(lambda x, y: _merc_to_ll(x, y), g) for g in gs]  # noqa: E731
    files = []
    files += _shp(d, f"{p}_areaOfInterestA_r1_v1", _gdf(to4326([_px(0, 0, 15, 20)]), "EPSG:4326", emsr_id=["EMSR9"]))
    files += _shp(d, f"{p}_observedEventA_r1_v1", _gdf(to4326([_px(8, 0, 13, 12), _px(0, 0, 1, 1)]), "EPSG:4326",
                                                         event_type=["5-Flood", "5-Flood"],
                                                         notation=["Flooded area", "Flood trace"], dmg_src_id=[3, 2]))
    files += _shp(d, f"{p}_hydrographyA_r1_v1", _gdf(to4326([_px(2, 2, 10, 10), _px(4, 4, 6, 6), _px(12, 15, 14, 17)]),
                                                       "EPSG:4326", obj_type=["BH080-Lake", "BA030-Island",
                                                                              "BH090-Land Subject to Inundation"]))
    files += _shp(d, f"{p}_imageFootprintA_r1_v1", _gdf(to4326([_px(0, 0, 20, 20), _px(0, 15, 2, 20)]), "EPSG:4326",
                                                          obj_type=["Image Footprint", "Not Analysed - No data"]))
    files += _shp(d, f"{p}_source_r1_v1", gpd.GeoDataFrame(
        {"src_id": [994, 1, 2, 3], "src_date": ["Not Applicable", "22/01/2020", "18/02/2020", "19/02/2020"],
         "eventphase": ["Pre-event", "Pre-event", "Post-event", "Post-event"]},
        geometry=[None] * 4, crs="EPSG:4326"))
    zp = _zip(tmp_path / f"{p}_r1_RTP01_v1_vector.zip", files)
    L = K.read_layers(zp, "EPSG:3857")
    assert L.generation == "2020"
    assert L.post_dates == ["2020-02-19"]                   # only the image the flood polygons cite (src 3)
    assert L.notes["n_flood"] == 1 and L.notes["n_water"] == 1 and L.notes["n_island"] == 1
    t = _tile()
    w = K.burn_tile(L, t.transform(), t.shape, t.bounds())
    assert (w[:, 15:] == 255).all() and (w[15:, 0:2] == 255).all()
    assert (w[2:10, 2:4] == 1).all() and (w[4:6, 4:6] == 0).all()     # island inside the lake stays land
    assert (w[0:12, 10:13] == 2).all() and w[0, 0] == 0                # flood trace is not flood
    assert (w[15:17, 12:14] == 0).all()                                # land subject to inundation is not water


def test_read_layers_2015_package(tmp_path):
    """2015 packages: crisis_information_poly with per-polygon src_date, hydrography_poly with subtype codes."""
    d = tmp_path / "pkg"
    d.mkdir()
    p = "EMSR147_02COCKERMOUTH_01DELINEATION_v1_51000"
    files = []
    files += _shp(d, f"{p}_area_of_interest", _gdf([_px(0, 0, 20, 20)], "EPSG:3857", name=["a"]))
    files += _shp(d, f"{p}_crisis_information_poly", _gdf(
        [_px(0, 0, 5, 5), _px(10, 10, 12, 12)], "EPSG:3857", src_date=["2015-12-07", "2015-12-07"],
        interpret=["Flooded Area", "Not Analysed"], subtype=["EM009 - Flood", "EM009 - Flood"]))
    files += _shp(d, f"{p}_hydrography_poly", _gdf([_px(15, 15, 20, 20)], "EPSG:3857", subtype=["BH080 - Lake"]))
    zp = _zip(tmp_path / "EMSR147_02COCKERMOUTH_DELINEATION_OVERVIEW_v1_vector.zip", files)
    L = K.read_layers(zp, "EPSG:3857")
    assert L.generation == "2015" and L.post_dates == ["2015-12-07"]
    t = _tile()
    w = K.burn_tile(L, t.transform(), t.shape, t.bounds())
    assert (w[0:5, 0:5] == 2).all() and (w[10:12, 10:12] == 255).all() and (w[15:, 15:] == 1).all()
    assert (w == 0).sum() == 400 - 25 - 4 - 25


def _merc_to_ll(x, y):
    from pyproj import Transformer

    return Transformer.from_crs(3857, 4326, always_xy=True).transform(x, y)


def test_monitoring_package_read_at_one_date(tmp_path):
    """A monitoring package repeats the earlier image's polygons: reading it at one date burns only that date's flood
    polygons and ignores everything outside that date's image footprint."""
    d = tmp_path / "pkg"
    d.mkdir()
    p = "EMSR9_AOI01_DEL_MONIT01"
    files = []
    files += _shp(d, f"{p}_areaOfInterestA_r1_v1", _gdf([_px(0, 0, 20, 20)], emsr_id=["EMSR9"]))
    files += _shp(d, f"{p}_observedEventA_r1_v1", _gdf([_px(0, 0, 4, 4), _px(12, 0, 16, 4)], event_type=["5-Flood"] * 2,
                                                         notation=["Flooded area"] * 2, dmg_src_id=[2, 3]))
    files += _shp(d, f"{p}_imageFootprintA_r1_v1", _gdf([_px(0, 0, 20, 20), _px(0, 0, 20, 10)],
                                                          obj_type=["Image Footprint"] * 2, or_src_id=[2, 3]))
    files += _shp(d, f"{p}_source_r1_v1", gpd.GeoDataFrame(
        {"src_id": [1, 2, 3], "src_date": ["01/02/2020", "18/02/2020", "21/02/2020"],
         "eventphase": ["Pre-event", "Post-event", "Post-event"]}, geometry=[None] * 3, crs="EPSG:3857"))
    L = K.read_layers(_zip(tmp_path / f"{p}_r1_RTP01_v1_vector.zip", files), "EPSG:3857")
    assert L.post_dates == ["2020-02-18", "2020-02-21"] and L.footprints.keys() == {"2020-02-18", "2020-02-21"}
    t = _tile()
    w_all = K.burn_tile(L, t.transform(), t.shape, t.bounds())
    assert (w_all[0:4, 0:4] == 2).all() and (w_all[0:4, 12:16] == 2).all() and (w_all != 255).all()
    assert K.closest_date(L.post_dates, "2020-02-20") == "2020-02-21"
    assert K.closest_date(L.post_dates, "2020-02-19") == "2020-02-18"          # tie (1 day each) -> earlier
    assert K.closest_date(L.post_dates, None) is None and K.closest_date([], "2020-02-19") is None
    late = L.at_date("2020-02-21")
    w = K.burn_tile(late, t.transform(), t.shape, t.bounds())
    assert (w[0:4, 0:4] == 0).all() and (w[0:4, 12:16] == 2).all()           # earlier image's polygon dropped
    assert (w[10:, :] == 255).all() and (w[:10, :] != 255).all()              # outside the 21 Feb footprint
    early = L.at_date("2020-02-18")
    w = K.burn_tile(early, t.transform(), t.shape, t.bounds())
    assert (w[0:4, 0:4] == 2).all() and (w[0:4, 12:16] == 0).all() and (w != 255).all()
    assert L.at_date(None) is L
