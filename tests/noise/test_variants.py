"""N18 operator variants: shift_fixed (one offset direction per realisation) and boundary_dilate
(dilation only), and the guarantee that adding them changed nothing about the four original types."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from geocv.noise import GENERATORS, KNOB_BOUNDS, NOISE_TYPES, VARIANT_GENERATORS, VARIANT_TYPES, corrupt
from geocv.noise.calibrate import TileSet, calibrate
from geocv.noise.generators import _translate, boundary, shift
from geocv.noise.pack import build_header, pack_masks
from geocv.noise.rng import ALL_TYPES, VARIANT_OF, fixed_direction, realise_knob, tile_rng
from noise_testlib import BURN_IGNORE, FLAIR_CLASSES, FLAIR_IGNORE

# sha256 over the four original types' outputs on the synthetic fixtures, recorded (before the
# variants existed) with the loop of _digest below. A change here means an existing mask file would change its sha.
ORIGINAL_DIGEST = {
    "binary": "fddc1b7f234272459087fa00519595a817ceb3af365cc29c416fb56d4f28825d",
    "multiclass": "f518d9f0155dd9e95193fd147e1b0e8f9eb16cc737901db5a8036ee9f069c3c5",
}
KNOBS = {"shift": 5.5, "coarse": 7.25, "boundary": 3.5, "omission": 0.4}


def _digest(tiles: dict[str, np.ndarray], ignore: int) -> str:
    h = hashlib.sha256()
    for t in NOISE_TYPES:
        for seed in (1, 2):
            for tid in sorted(tiles):
                out = corrupt(tiles[tid], t, KNOBS[t], tile_id=tid, noise_seed=seed, ignore_index=ignore)
                h.update(f"{t}/{seed}/{tid}".encode())
                h.update(np.ascontiguousarray(out).tobytes())
    return h.hexdigest()


def test_the_four_original_types_are_byte_for_byte_unchanged(binary_tiles, multiclass_tiles):
    assert _digest(binary_tiles, BURN_IGNORE) == ORIGINAL_DIGEST["binary"]
    assert _digest(multiclass_tiles, FLAIR_IGNORE) == ORIGINAL_DIGEST["multiclass"]


def test_registries_keep_the_four_types_apart_from_the_variants():
    assert NOISE_TYPES == ("shift", "coarse", "boundary", "omission") and tuple(GENERATORS) == NOISE_TYPES
    assert VARIANT_TYPES == ("shift_fixed", "boundary_dilate") and tuple(VARIANT_GENERATORS) == VARIANT_TYPES
    assert ALL_TYPES == NOISE_TYPES + VARIANT_TYPES and not set(VARIANT_GENERATORS) & set(GENERATORS)
    assert VARIANT_OF == {"shift_fixed": "shift", "boundary_dilate": "boundary"}
    assert all(KNOB_BOUNDS[v] == KNOB_BOUNDS[VARIANT_OF[v]] for v in VARIANT_TYPES)
    with pytest.raises(ValueError):
        tile_rng(1, "t", "shift_biased")


def test_a_variant_has_its_own_stream(binary_tiles):
    """The stream is salted by the type name, so a variant never replays (or disturbs) the draws of its base type."""
    a = tile_rng(1, "burn_000", "shift").random(4)
    b = tile_rng(1, "burn_000", "shift_fixed").random(4)
    assert not np.allclose(a, b)
    assert np.array_equal(a, tile_rng(1, "burn_000", "shift").random(4))


def test_translate_is_the_translation_of_shift(binary_tiles, multiclass_tiles):
    """_translate (used by shift_fixed) reproduces shift exactly when given shift's own draws."""
    for tiles, ignore in ((binary_tiles, BURN_IGNORE), (multiclass_tiles, FLAIR_IGNORE)):
        for tid, m in tiles.items():
            for knob in (0.0, 2.5, 9.0, 40.0, 200.0):
                rng = tile_rng(3, tid, "shift")
                angle, u = rng.uniform(0.0, 2.0 * np.pi), rng.random()
                want = shift(m, knob, tile_rng(3, tid, "shift"), ignore)
                assert np.array_equal(_translate(m, realise_knob(knob, u), angle, ignore), want)


@pytest.mark.parametrize("variant", VARIANT_TYPES)
def test_variant_contract(variant, binary_tiles, multiclass_tiles):
    """Ignore pixels never move, shape and dtype are kept, no new class appears, the result is deterministic."""
    for tiles, ignore in ((binary_tiles, BURN_IGNORE), (multiclass_tiles, FLAIR_IGNORE)):
        for tid, m in tiles.items():
            for knob in (0.0, 1.5, 6.0, 30.0):
                out = corrupt(m, variant, knob, tile_id=tid, noise_seed=2, ignore_index=ignore)
                assert out.shape == m.shape and out.dtype == m.dtype
                assert np.array_equal(out == ignore, m == ignore)
                assert set(np.unique(out)) <= set(np.unique(m))
                assert np.array_equal(out, corrupt(m, variant, knob, tile_id=tid, noise_seed=2, ignore_index=ignore))
                if knob == 0.0:
                    assert np.array_equal(out, m)


def test_shift_fixed_moves_every_tile_the_same_way():
    """One direction per realisation: a single labelled pixel lands on the same offset in every tile, the offset is
    the one fixed_direction gives, and another noise seed gives another direction."""
    k = 9
    offsets = {}
    for seed in (1, 2, 3, 4):
        seen = set()
        for i in range(12):
            m = np.zeros((64, 64), np.uint8)
            m[32, 32] = 1
            out = corrupt(m, "shift_fixed", float(k), tile_id=f"t{i}", noise_seed=seed, ignore_index=None)
            ys, xs = np.nonzero(out)
            assert len(ys) == 1
            seen.add((int(ys[0]) - 32, int(xs[0]) - 32))
        assert len(seen) == 1, f"seed {seed}: tiles moved in different directions {seen}"
        a = fixed_direction(seed)
        assert seen == {(int(np.rint(k * np.sin(a))), int(np.rint(k * np.cos(a))))}
        offsets[seed] = seen.pop()
    assert len(set(offsets.values())) > 1
    # the base type, by contrast, draws a direction per tile
    base = set()
    for i in range(12):
        m = np.zeros((64, 64), np.uint8)
        m[32, 32] = 1
        ys, xs = np.nonzero(corrupt(m, "shift", float(k), tile_id=f"t{i}", noise_seed=1, ignore_index=None))
        base.add((int(ys[0]) - 32, int(xs[0]) - 32))
    assert len(base) > 3


def test_shift_fixed_magnitude_is_monotone_in_the_knob():
    m = np.zeros((64, 64), np.uint8)
    m[32, 32] = 1
    last = -1.0
    for knob in (0.0, 1.0, 2.5, 4.0, 8.0, 16.0):
        ys, xs = np.nonzero(corrupt(m, "shift_fixed", knob, tile_id="t", noise_seed=5, ignore_index=None))
        d = float(np.hypot(ys[0] - 32, xs[0] - 32))
        assert d >= last - 1e-9
        last = d


def test_boundary_dilate_only_grows_one_class(binary_tiles, multiclass_tiles):
    for tid, m in binary_tiles.items():   # binary: the foreground only ever gains pixels
        prev = m == 1
        for knob in (1.0, 3.0, 8.0):
            out = corrupt(m, "boundary_dilate", knob, tile_id=tid, noise_seed=1, ignore_index=BURN_IGNORE)
            fg = out == 1
            assert np.all(fg[m == 1]) and np.all(fg[prev]), "dilation removed foreground"
            prev = fg
    grew = 0
    for tid, m in multiclass_tiles.items():   # multi-class: exactly one class gains, every changed pixel joins it
        out = corrupt(m, "boundary_dilate", 4.0, tile_id=tid, noise_seed=1, ignore_index=FLAIR_IGNORE)
        changed = out != m
        if changed.any():
            cls = np.unique(out[changed])
            assert cls.size == 1 and np.all(out[m == cls[0]] == cls[0])
            grew += 1
    assert grew > len(multiclass_tiles) // 2


def test_boundary_dilate_differs_from_the_symmetric_type(binary_tiles):
    """The symmetric type erodes about half the tiles; the variant never does."""
    eroded = 0
    for tid, m in binary_tiles.items():
        sym = boundary(m, 4.0, tile_rng(1, tid, "boundary"), BURN_IGNORE)
        eroded += int((sym == 1).sum() < (m == 1).sum())
    assert eroded > 0


@pytest.mark.parametrize("variant", VARIANT_TYPES)
def test_variant_calibrates_to_a_target_and_packs(variant, multiclass_tiles):
    with TileSet(multiclass_tiles, FLAIR_CLASSES, FLAIR_IGNORE) as ts:
        cal = calibrate(ts, variant, 0.85, noise_seed=1)
        assert cal.converged and abs(cal.miou - 0.85) <= 0.01
        _stats, noisy = ts.evaluate(variant, cal.knob, 1, collect=True)
    header = build_header(noisy, dataset="toy", noise_type=variant, level="L2", knob=cal.knob, noise_seed=1,
                          clean_mask_sha=None, ignore_index=FLAIR_IGNORE)
    header, _packed = pack_masks(noisy, header)
    assert header["type"] == variant and len(header["mask_sha"]) == 64


def test_run_with_a_tile_list_a_custom_level_and_a_raised_bound(binary_tiles, tmp_path):
    """The N16 path of the CLI: a level of its own (LM) with its own target, calibrated on the tiles of a train/val
    list only (--tiles-from), with a raised knob bound (--knob-max); the mask files cover exactly those tiles."""
    import json

    from geocv.noise.calibrate import DatasetSpec, run
    from geocv.noise.pack import PackedMasks

    src = tmp_path / "masks"
    src.mkdir()
    for tid, m in binary_tiles.items():
        np.save(src / f"{tid}.npy", m)
    ids = sorted(binary_tiles)
    listed = {"train": ids[:10], "val": ids[10:14]}
    (tmp_path / "list.json").write_text(json.dumps(listed))
    table = run(spec=DatasetSpec("toy", 2, BURN_IGNORE, 30.0), masks_dir=src, types=["coarse", "shift_fixed"],
                levels=["LM"], realisations=[1, 2], out_dir=tmp_path / "out", calibration_out=tmp_path / "cal.json",
                hashes_path=tmp_path / "hashes.txt", targets={"LM": 0.8}, tiles_from=tmp_path / "list.json",
                knob_max={"coarse": 96.0}, log=lambda s: None)
    assert table["n_tiles"] == 14 and table["tiles_from"].endswith("list.json") and table["knob_max"] == {"coarse": 96.0}
    assert not table["failed"] and {e["type"] for e in table["entries"]} == {"coarse", "shift_fixed"}
    for e in table["entries"]:
        assert e["level"] == "LM" and abs(e["achieved_miou"] - 0.8) <= 0.01
        pm = PackedMasks.open(tmp_path / "out" / e["realisations"][0]["file"])
        assert sorted(pm.tile_ids) == sorted(listed["train"] + listed["val"]) and pm.header["level"] == "LM"
        assert pm.verify()
        pm.close()
    with pytest.raises(KeyError):
        (tmp_path / "bad.json").write_text(json.dumps({"train": ["nope"], "val": [ids[0]]}))
        run(spec=DatasetSpec("toy", 2, BURN_IGNORE, 30.0), masks_dir=src, types=["coarse"], levels=["LM"],
            realisations=[1], out_dir=tmp_path / "o2", calibration_out=tmp_path / "c2.json",
            hashes_path=tmp_path / "h2.txt", targets={"LM": 0.8}, tiles_from=tmp_path / "bad.json", log=lambda s: None)
