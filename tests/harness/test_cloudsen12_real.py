"""CloudSEN12 s2cloudless weak layer (geocv.data.cloudsen12_real): threshold rule, class mapping, pad handling,
grid alignment and the tortilla range-read path, on synthetic arrays and an in-memory fake tortilla (no network)."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from harness_helpers import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from rasterio.transform import Affine  # noqa: E402

from geocv.data import cloudsen12_real as C  # noqa: E402

GT = (790000.0, 10.0, 0.0, 3116900.0, 0.0, -10.0)   # GDAL geotransform of a GB-2 tile (STAC order)
CRS = "EPSG:32645"


def _padded(win: np.ndarray, size: int = 512) -> np.ndarray:
    out = np.zeros((size, size), np.uint8)
    out[:win.shape[0], :win.shape[1]] = win
    return out


def _geotiff(arr: np.ndarray, gt=GT, crs=CRS) -> bytes:
    from rasterio.io import MemoryFile

    with MemoryFile() as mf:
        with mf.open(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype.name, crs=crs,
                     transform=Affine.from_gdal(*gt)) as f:
            f.write(arr, 1)
        return bytes(mf.read())


def _tortilla(items: list[tuple[str, bytes]], extra_cols: dict | None = None) -> bytes:
    """A tortilla blob: 18-byte header ('#y', footer offset, footer length), payloads, parquet footer."""
    body, offs, lens, pos = b"", [], [], 200     # payloads start at byte 200, as in the release
    for _, b in items:
        offs.append(pos)
        lens.append(len(b))
        body += b
        pos += len(b)
    cols = {"tortilla:id": [n for n, _ in items], "tortilla:offset": offs, "tortilla:length": lens}
    cols.update(extra_cols or {})
    sink = io.BytesIO()
    pq.write_table(pa.table(cols), sink)
    footer = sink.getvalue()
    head = b"#y" + pos.to_bytes(8, "little") + len(footer).to_bytes(8, "little")
    return head + b"\0" * (200 - len(head)) + body + footer


def _reader(blobs: dict[str, bytes]):
    calls = []

    def read(part: str, offset: int, length: int) -> bytes:
        calls.append((part, offset, length))
        b = blobs[part][offset:offset + length]
        assert len(b) == length
        return b

    read.calls = calls
    return read


# --------------------------------------------------------------------------- threshold rule


def test_disk_is_skimage_disk():
    assert C.disk(1).tolist() == [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    sk = pytest.importorskip("skimage.morphology")
    for r in (1, 2, 3):
        assert np.array_equal(C.disk(r), sk.disk(r).astype(np.uint8))


def test_threshold_is_strict_above_40_percent():
    assert not C.s2cloudless_cloud(np.full((20, 20), 40), average_over=0, dilation_size=0).any()
    for avg, dil in ((0, 0), (1, 1)):
        assert not C.s2cloudless_cloud(np.full((20, 20), 39), average_over=avg, dilation_size=dil).any()
        assert C.s2cloudless_cloud(np.full((20, 20), 41), average_over=avg, dilation_size=dil).all()
    # float64 averaging as in s2cloudless: 5 x 0.2 x 0.40 = 0.4000000000000001 > 0.4, so a plus-mean of exactly
    # 40 % is cloud once averaged (kept bit-identical to the reference; see the reference-pipeline test)
    assert C.s2cloudless_cloud(np.full((20, 20), 40), dilation_size=0).all()


def test_averaging_and_dilation_follow_s2cloudless_defaults():
    p = np.zeros((15, 15), np.uint8)
    p[7, 7] = 100                                           # lone pixel: mean over the 5-px plus is 20 % -> clear
    assert C.s2cloudless_cloud(p, average_over=0, dilation_size=0).sum() == 1
    assert C.s2cloudless_cloud(p).sum() == 0
    p[:] = 0
    p[6:9, 6:9] = 100                                       # 3x3 block survives averaging (corners 60 %), then the
    assert C.s2cloudless_cloud(p, dilation_size=0).sum() == 9   # radius-1 disk dilation grows it to the 5x5 minus
    assert C.s2cloudless_cloud(p).sum() == 21                   # its four corners


def test_matches_reference_scipy_skimage_pipeline():
    """Same output as s2cloudless 1.6 get_mask_from_prob: scipy convolve(disk/sum) > t, skimage dilation(disk)."""
    sk = pytest.importorskip("skimage.morphology")
    from scipy.ndimage import convolve

    rng = np.random.default_rng(0)
    prob = (rng.random((64, 64)) ** 2 * 100).round().astype(np.uint8)
    for t, a, d in ((0.4, 1, 1), (0.4, 2, 2), (0.3, 0, 1), (0.6, 1, 0)):
        x = prob.astype(np.float64) / 100
        if a:
            x = convolve(x, sk.disk(a) / np.sum(sk.disk(a)))
        ref = (x > t).astype(np.int8)
        if d:
            ref = sk.dilation(ref, sk.disk(d))
        assert np.array_equal(C.s2cloudless_cloud(prob, t, a, d), ref.astype(bool))


# --------------------------------------------------------------------------- weak label layout and mapping


def test_weak_label_classes_pad_and_invalid():
    from geocv.config import load_yaml

    names = load_yaml(ROOT / "configs" / "datasets" / "cloudsen12.yaml")["class_names"]
    assert names[C.CLEAR] == "clear" and names[C.THICK_CLOUD] == "thick_cloud" and C.IGNORE == 255
    rng = np.random.default_rng(1)
    win = rng.integers(0, 101, (509, 509)).astype(np.uint8)
    win[5, 5] = 250                                         # not a probability -> no data
    lab = C.weak_label(_padded(win))
    assert lab.shape == (512, 512) and lab.dtype == np.uint8
    assert (lab[509:, :] == 255).all() and (lab[:, 509:] == 255).all()
    assert lab[5, 5] == 255
    inside = lab[:509, :509]
    assert set(np.unique(inside).tolist()) == {0, 1, 255}
    expect = C.s2cloudless_cloud(np.where(win > 100, 0, win))
    ok = np.ones_like(expect)
    ok[5, 5] = False
    assert np.array_equal(inside[ok] == C.THICK_CLOUD, expect[ok])
    with pytest.raises(ValueError):
        C.weak_label(np.zeros((509, 509), np.uint8))


def test_weak_label_borders_reflect_inside_the_patch_not_into_the_pad():
    win = np.zeros((509, 509), np.uint8)
    win[507:509, :] = 50                                    # last two patch rows at 50 %
    lab = C.weak_label(_padded(win), dilation_size=0)
    # reflect at the patch edge: row 508 averages to 50 % (cloud); averaging into the zero pad would give 40 % (clear)
    assert (lab[508, :509] == C.THICK_CLOUD).all()
    assert (lab[506, :509] == C.CLEAR).all()


# --------------------------------------------------------------------------- alignment


def test_check_alignment():
    t = Affine.from_gdal(*GT)
    assert C.check_alignment("EPSG:32645", t, (512, 512), CRS, GT, (512, 512)) == []
    assert C.check_alignment("EPSG:32645", Affine.from_gdal(GT[0] + 10.0, *GT[1:]), (512, 512), CRS, GT, (512, 512))
    assert C.check_alignment("EPSG:32646", t, (512, 512), CRS, GT, (512, 512))
    assert C.check_alignment("EPSG:32645", t, (509, 509), CRS, GT, (512, 512))


def test_label_agreement():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 4, (512, 512))
    assert C.label_agreement(a, a.copy()) == 1.0
    b = np.roll(a, 1, axis=0)
    assert C.label_agreement(a, b) < 0.5
    c = a.copy()
    c[509:, :] = 9                                          # pad differences do not count in the 509 window
    assert C.label_agreement(a, c) == 1.0 and C.label_agreement(a, c, window=512) < 1.0


# --------------------------------------------------------------------------- tortilla path, end to end offline


def _fake_release(prob: np.ndarray, gt=GT):
    sample = _tortilla([("elevation", b"x" * 37), (C.LAYER, _geotiff(prob, gt)), ("vv", b"y" * 11)])
    part = _tortilla([("ROI_00001__A", b"z" * 50), ("ROI_00398__B", sample)],
                     {"roi_id": ["ROI_00001", "ROI_00398"], "s2_id": ["S2A_x", "S2A_y"]})
    return {"extra.taco": part}


def test_read_footer_and_item_offsets():
    rng = np.random.default_rng(3)
    prob = _padded(rng.integers(0, 101, (509, 509)).astype(np.uint8))
    read = _reader(_fake_release(prob))
    top = C.read_footer(read, "extra.taco")
    assert top["tortilla:id"].tolist() == ["ROI_00001__A", "ROI_00398__B"]
    off = int(top["tortilla:offset"].iloc[1])
    arr, crs, transform = C.decode_geotiff(C.read_item(read, "extra.taco", off, C.LAYER))
    assert np.array_equal(arr, prob) and transform.to_gdal() == GT and crs.to_string() == CRS
    with pytest.raises(KeyError):
        C.read_item(read, "extra.taco", off, "cloudmask_nonexistent")
    with pytest.raises(ValueError):
        C.parse_header(b"PK" + b"\0" * 16)


def test_process_tile_writes_checks_and_resumes(tmp_path):
    rng = np.random.default_rng(4)
    prob = _padded(rng.integers(0, 101, (509, 509)).astype(np.uint8))
    read = _reader(_fake_release(prob))
    top = C.read_footer(read, "extra.taco").set_index("tortilla:id", drop=False)
    rel = dict(top.loc["ROI_00398__B"]) | {"part": "extra.taco"}
    gb2 = {"stac:crs": CRS, "stac:geotransform": np.array(GT), "stac:raster_shape": np.array([512, 512]),
           "roi_id": "ROI_00398", "s2_id": "S2A_y", "real_proj_shape": 509}
    out, src = tmp_path / "out", tmp_path / "src"
    out.mkdir()
    src.mkdir()
    res = C.process_tile("ROI_00398__B", gb2, rel, read, out, src, C.Params())
    assert res["status"] == "written" and res["tif_bytes"] > 0
    lab = np.load(out / "ROI_00398__B.npy")
    assert np.array_equal(lab, C.weak_label(prob))
    assert (src / "ROI_00398__B.tif").is_file()
    # resume from the cached GeoTIFF, no reader at all
    (out / "ROI_00398__B.npy").unlink()
    assert C.process_tile("ROI_00398__B", gb2, None, None, out, src, C.Params())["status"] == "written"
    assert np.array_equal(np.load(out / "ROI_00398__B.npy"), lab)
    # a grid shifted by one pixel is refused and nothing is written
    shifted = gb2 | {"stac:geotransform": np.array(GT) + np.array([10.0, 0, 0, 0, 0, 0])}
    (out / "ROI_00398__B.npy").unlink()
    res = C.process_tile("ROI_00398__B", shifted, rel, read, out, src, C.Params())
    assert res["status"] == "misaligned" and not (out / "ROI_00398__B.npy").exists()
    # an id whose ROI / S2 product differs from the GB-2 row is refused before any download
    (src / "ROI_00398__B.tif").unlink()
    res = C.process_tile("ROI_00398__B", gb2 | {"s2_id": "S2B_other"}, rel, read, out, src, C.Params())
    assert res["status"] == "misaligned"


def test_real_pairs_reads_the_npy_and_scores_pad_as_agreement(tmp_path):
    from geocv.noise.real_pairs import _read_weak, measure_pair

    clean = np.zeros((512, 512), np.int64)
    clean[100:200, 100:200] = 1                             # thick cloud
    clean[300:350, 300:350] = 2                             # thin cloud: s2cloudless says clear here
    clean[400:420, 400:420] = 3                             # shadow
    prob = np.zeros((509, 509), np.uint8)
    prob[100:200, 100:200] = 90
    np.save(tmp_path / "t.npy", C.weak_label(_padded(prob), average_over=0, dilation_size=0))
    weak = _read_weak(tmp_path, "t", 255)
    assert weak.shape == clean.shape and (weak[509:, :] == 255).all()
    rep, masks = measure_pair([("t", clean, weak)], dataset="cloudsen12", condition="s2cloudless", n_classes=4,
                              ignore_index=255)
    assert rep.n_tiles == 1 and rep.per_class_iou[1] == pytest.approx(1.0)
    assert rep.per_class_iou[2] == pytest.approx(0.0) and rep.per_class_iou[3] == pytest.approx(0.0)
    assert (masks["t"][509:, :] == 0).all()                 # pad: weak ignore takes the clean value
