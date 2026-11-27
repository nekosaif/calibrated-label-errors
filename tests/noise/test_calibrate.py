from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from geocv.noise import NOISE_TYPES
from geocv.noise.calibrate import (
    CalibrationError,
    DatasetSpec,
    TileSet,
    append_hashes,
    calibrate,
    main,
    parse_realisations,
    parse_targets,
    run,
)
from geocv.noise.pack import PackedMasks, file_sha256

from noise_testlib import BURN_IGNORE, FLAIR_CLASSES, FLAIR_IGNORE


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
@pytest.mark.parametrize("target", [0.85, 0.70])
def test_calibration_converges_binary(noise_type, target, binary_tiles):
    with TileSet(binary_tiles, 2, BURN_IGNORE) as tiles:
        res = calibrate(tiles, noise_type, target, noise_seed=1, tol=0.01)
        assert res.converged and abs(res.miou - target) <= 0.01
        # the reported knob reproduces the reported mIoU
        stats, _ = tiles.evaluate(noise_type, res.knob, 1)
        assert stats.miou == pytest.approx(res.miou)
        # other realisations land near the target as well (D-7 check). The bound is loose
        # because 24 tiles x ~6 objects give a large per-realisation variance; on the real
        # train+val sets `run` records `within_tolerance` (±0.01) for every realisation.
        for r in (2, 3):
            m = tiles.evaluate(noise_type, res.knob, r)[0].miou
            assert abs(m - target) <= 0.05, (noise_type, r, m)


@pytest.mark.parametrize("noise_type,target", [("shift", 0.85), ("shift", 0.70), ("coarse", 0.85), ("coarse", 0.70), ("boundary", 0.85), ("omission", 0.95)])
def test_calibration_converges_multiclass(noise_type, target, multiclass_tiles):
    with TileSet(multiclass_tiles, FLAIR_CLASSES, FLAIR_IGNORE) as tiles:
        res = calibrate(tiles, noise_type, target, noise_seed=1, tol=0.01)
        assert res.converged and abs(res.miou - target) <= 0.01


def test_unreachable_target_raises(multiclass_tiles):
    # one class per tile on a 13-class Voronoi map cannot push mIoU down to 0.3
    with TileSet(multiclass_tiles, FLAIR_CLASSES, FLAIR_IGNORE) as tiles:
        with pytest.raises(CalibrationError):
            calibrate(tiles, "omission", 0.3, noise_seed=1)


def test_pool_matches_inline(binary_tiles):
    with TileSet(binary_tiles, 2, BURN_IGNORE, workers=1) as t1, TileSet(binary_tiles, 2, BURN_IGNORE, workers=3) as t3:
        s1, m1 = t1.evaluate("boundary", 2.5, 4, boundary_d=3, collect=True)
        s3, m3 = t3.evaluate("boundary", 2.5, 4, boundary_d=3, collect=True)
        assert np.array_equal(s1.cm, s3.cm) and s1.changed == s3.changed
        assert s1.boundary_miou == pytest.approx(s3.boundary_miou)
        assert set(m1) == set(m3) and all(np.array_equal(m1[k], m3[k]) for k in m1)


def test_tileset_validation(binary_tiles):
    bad = dict(binary_tiles)
    k = next(iter(bad))
    bad[k] = bad[k].copy()
    bad[k][0, 0] = 7
    with pytest.raises(ValueError):
        TileSet(bad, 2, BURN_IGNORE)
    with pytest.raises(ValueError):
        TileSet({}, 2, BURN_IGNORE)


def test_parsers():
    assert parse_realisations("1-5") == [1, 2, 3, 4, 5]
    assert parse_realisations("1,2,6-8") == [1, 2, 6, 7, 8]
    with pytest.raises(ValueError):
        parse_realisations("1,1")
    assert parse_targets(None) == {"L1": 0.85, "L2": 0.70}
    assert parse_targets("L1=0.9,L2=0.6") == {"L1": 0.9, "L2": 0.6}


def test_append_hashes_dedupes(tmp_path):
    h = tmp_path / "configs" / "hashes.txt"
    f = tmp_path / "configs" / "masks" / "abc.npz"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    append_hashes(h, [("ff" * 32, f)])
    append_hashes(h, [("ff" * 32, f)])
    assert h.read_text().splitlines() == [f"{'ff' * 32}  masks/abc.npz"]
    # A second sha for the same path is a regenerated artefact: refused (grid.py bind-masks would
    # reject the file as 'conflicting sha' anyway), the file is left as it was.
    with pytest.raises(ValueError, match="already listed"):
        append_hashes(h, [("ee" * 32, f)])
    assert h.read_text().splitlines() == [f"{'ff' * 32}  masks/abc.npz"]


def _write_npy_dir(tiles, path):
    path.mkdir(parents=True)
    for tid, m in tiles.items():
        np.save(path / f"{tid}.npy", m)


def test_run_end_to_end_binary(binary_tiles, tmp_path):
    masks_dir = tmp_path / "burn_npy"
    _write_npy_dir(binary_tiles, masks_dir)
    out = tmp_path / "configs" / "masks"
    cal = tmp_path / "configs" / "noise" / "calibration_burn_scars.json"
    hashes = tmp_path / "configs" / "hashes.txt"
    logs: list[str] = []
    table = run(
        spec=DatasetSpec("burn_scars", 2, BURN_IGNORE, 30.0),
        masks_dir=masks_dir,
        types=["shift", "boundary"],
        levels=["L1", "L2"],
        realisations=[1, 2],
        out_dir=out,
        calibration_out=cal,
        hashes_path=hashes,
        workers=2,
        log=logs.append,
    )
    assert cal.exists() and json.loads(cal.read_text()) == table
    assert table["boundary_d_px"] == 3 and table["n_tiles"] == len(binary_tiles)
    assert len(table["entries"]) == 4
    files = sorted(p for p in out.glob("*.npz") if not p.is_symlink())
    assert len(files) == 8
    aliases = sorted(p for p in out.glob("*.npz") if p.is_symlink())
    assert len(aliases) == 8 and all(a.resolve().parent == out.resolve() for a in aliases)
    hash_lines = hashes.read_text().splitlines()
    assert len(hash_lines) == 8
    for e in table["entries"]:
        assert abs(e["achieved_miou"] - e["target"]) <= 0.01
        assert e["knob_unit"] == "px"
        assert set(e["per_class_iou"]) == {"0", "1"}
        assert 0 < e["pixel_change_rate"] < 1
        assert 0 <= e["boundary_miou_drop"] <= 1
        for rec in e["realisations"]:
            p = out / rec["file"]
            assert p.exists() and p.name == f"{rec['file_sha256']}.npz"
            assert file_sha256(p) == rec["file_sha256"]
            assert rec["alias"] == f"burn_scars_{e['type']}_{e['level']}_r{rec['noise_seed']}.npz"
            assert (out / rec["alias"]).resolve() == p.resolve()
            assert f"{rec['file_sha256']}  masks/{rec['alias']}" in hash_lines
            pm = PackedMasks.open(p)
            assert pm.verify()
            assert pm.header["clean_mask_sha"] == table["clean_mask_sha"]
            assert pm.header["knob"] == e["knob"] and pm.header["noise_seed"] == rec["noise_seed"]
            assert pm.header["type"] == e["type"] and pm.header["level"] == e["level"]
            # the shipped masks obey the ignore invariant and reproduce the score
            for tid, clean in binary_tiles.items():
                noisy = pm.get(tid)
                assert np.array_equal(noisy == BURN_IGNORE, clean == BURN_IGNORE)
            pm.close()
    # C21 record from the L2 boundary knob
    assert table["c21"]["d_px"] >= 3 and table["c21"]["d_m"] == table["c21"]["d_px"] * 30.0
    # realisation 1 of L2 differs from realisation 2 (D-7: one mask per seed)
    l2 = [e for e in table["entries"] if e["level"] == "L2"][0]
    assert l2["realisations"][0]["mask_sha"] != l2["realisations"][1]["mask_sha"]


def test_cli_main_multiclass(multiclass_tiles, tmp_path, monkeypatch):
    masks_dir = tmp_path / "flair_npy"
    _write_npy_dir(multiclass_tiles, masks_dir)
    out = tmp_path / "masks"
    cal = tmp_path / "calibration_flair2.json"
    hashes = tmp_path / "hashes.txt"
    argv = [
        "--dataset", "flair2", "--masks-dir", str(masks_dir), "--types", "coarse", "--levels", "L1",
        "--realisations", "1", "--out", str(out), "--calibration-out", str(cal), "--hashes", str(hashes),
        "--ignore-index", str(FLAIR_IGNORE), "--workers", "1",
    ]
    assert main(argv) == 0
    table = json.loads(cal.read_text())
    assert table["n_classes"] == 13 and table["ignore_index"] == FLAIR_IGNORE
    assert len(table["entries"]) == 1 and abs(table["entries"][0]["achieved_miou"] - 0.85) <= 0.01
    assert len([p for p in out.glob("*.npz") if not p.is_symlink()]) == 1
    # flair2 without an ignore value is refused (GB-2 config decides it)
    with pytest.raises(SystemExit):
        main([a for a in argv if a not in ("--ignore-index", str(FLAIR_IGNORE))])
    # unknown noise type
    with pytest.raises(SystemExit):
        main(argv[:4] + ["--types", "speckle"])


def test_run_records_unreachable_cell_and_continues(multiclass_tiles, tmp_path):
    """Omission L2 with one class per tile is unreachable on 13-class maps: the table says so, other cells are produced."""
    masks_dir = tmp_path / "flair_npy"
    _write_npy_dir(multiclass_tiles, masks_dir)
    out = tmp_path / "masks"
    cal = tmp_path / "calibration_flair2.json"
    hashes = tmp_path / "hashes.txt"
    logs: list[str] = []
    table = run(
        spec=DatasetSpec("flair2", FLAIR_CLASSES, FLAIR_IGNORE, 0.2),
        masks_dir=masks_dir, types=["omission", "shift"], levels=["L2"], realisations=[1],
        out_dir=out, calibration_out=cal, hashes_path=hashes, workers=1, log=logs.append,
    )
    assert [f["type"] for f in table["failed"]] == ["omission"]
    omi, sh = table["entries"]
    assert omi["type"] == "omission" and "error" in omi and "classes-per-tile" in omi["error"]
    assert sh["type"] == "shift" and abs(sh["achieved_miou"] - 0.70) <= 0.01
    assert len([p for p in out.glob("*.npz") if not p.is_symlink()]) == 1 and "c21" not in table
    assert any(s.startswith("FAILED omission") for s in logs)


def test_omission_escalation_reaches_l2_and_is_recorded(multiclass_tiles, tmp_path):
    masks_dir = tmp_path / "flair_npy"
    _write_npy_dir(multiclass_tiles, masks_dir)
    out = tmp_path / "masks"
    cal = tmp_path / "calibration_flair2.json"
    argv = [
        "--dataset", "flair2", "--masks-dir", str(masks_dir), "--types", "omission", "--levels", "L2",
        "--realisations", "1,2", "--out", str(out), "--calibration-out", str(cal), "--hashes", str(tmp_path / "h.txt"),
        "--ignore-index", str(FLAIR_IGNORE), "--workers", "1", "--omission-classes-per-tile", "3",
    ]
    assert main(argv) == 0
    table = json.loads(cal.read_text())
    e = table["entries"][0]
    assert abs(e["achieved_miou"] - 0.70) <= 0.01 and e["params"] == {"classes_per_tile": 3}
    assert table["type_params"] == {"omission": {"classes_per_tile": 3}}
    for rec in e["realisations"]:
        pm = PackedMasks.open(out / rec["file"])
        assert pm.header["params"] == {"classes_per_tile": 3} and pm.verify()
        pm.close()
    # the default (one class per tile) exits non-zero on the same data
    assert main(argv[:-2]) == 1


def test_dataset_yaml_source_matches_harness_tile_ids(tmp_path):
    """`--masks-dir configs/datasets/toy.yaml` yields the harness's own tile ids (train + validation)."""
    pytest.importorskip("torch")
    from geocv.noise.calibrate import iter_dataset_masks, load_tiles
    from geocv.data.tiles import list_tile_ids
    from geocv.config import REPO_ROOT, load_yaml

    ds_yaml = REPO_ROOT / "configs" / "datasets" / "toy.yaml"
    ds_y = load_yaml(ds_yaml)
    expected = list_tile_ids(ds_y, "train") + list_tile_ids(ds_y, "validation")
    got = dict(iter_dataset_masks(ds_yaml))
    assert sorted(got) == sorted(expected) and len(got) == len(expected)
    assert all(m.ndim == 2 and np.issubdtype(m.dtype, np.integer) for m in got.values())
    with load_tiles(ds_yaml, DatasetSpec("toy", 3, 255, 1.0), workers=1) as tiles:
        assert sorted(tiles.tile_ids) == sorted(expected)
