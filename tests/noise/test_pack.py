from __future__ import annotations

import json

import numpy as np
import pytest

from geocv.noise.pack import (
    HEADER_KEY,
    PackedMasks,
    bits_for,
    build_header,
    clean_mask_sha,
    file_sha256,
    pack_array,
    pack_masks,
    payload_sha,
    unpack_array,
    write_npz,
)

from noise_testlib import BURN_IGNORE, FLAIR_IGNORE


def test_bits_for():
    assert [bits_for(n) for n in (1, 2, 3, 4, 5, 16, 17, 256)] == [1, 1, 2, 2, 4, 4, 8, 8]
    with pytest.raises(NotImplementedError):
        bits_for(257)


@pytest.mark.parametrize("bits,codes", [(1, [0, 1]), (2, [0, 1, 2]), (4, list(range(13))), (8, list(range(13)) + [255])])
def test_pack_unpack_roundtrip(bits, codes):
    rng = np.random.default_rng(bits)
    codes_arr = np.array(codes, np.int64)
    for shape in [(7, 5), (16, 16), (1, 3), (33, 31)]:
        arr = codes_arr[rng.integers(0, len(codes), size=shape)].astype(np.uint8)
        packed = pack_array(arr, codes_arr, bits)
        assert packed.dtype == np.uint8
        assert packed.size == -(-arr.size * bits // 8)
        back = unpack_array(packed, shape, arr.dtype, codes_arr, bits)
        assert back.dtype == arr.dtype and np.array_equal(back, arr)
    with pytest.raises(ValueError):
        pack_array(np.array([[max(codes) + 1]], np.int64), codes_arr, bits)


def _header_and_packed(tiles, ignore, **kw):
    header = build_header(
        tiles, dataset=kw.get("dataset", "synthetic"), noise_type="shift", level="L1", knob=3.25, noise_seed=1,
        clean_mask_sha="0" * 64, ignore_index=ignore,
    )
    return pack_masks(tiles, header)


# burn: codes {0, 1, 2} -> 2 bits; FLAIR: 13 classes + ignore 255 = 14 codes -> 4 bits
@pytest.mark.parametrize("which,ignore,bits", [("binary", BURN_IGNORE, 2), ("multi", FLAIR_IGNORE, 4)])
def test_npz_roundtrip_bit_exact_and_sha_stable(which, ignore, bits, binary_tiles, multiclass_tiles, tmp_path):
    tiles = binary_tiles if which == "binary" else multiclass_tiles
    header, packed = _header_and_packed(tiles, ignore)
    assert header["bits"] == bits
    assert header["tile_ids"] == sorted(tiles)
    p1 = write_npz(tmp_path / "a", header, packed)
    header2, packed2 = _header_and_packed(dict(reversed(list(tiles.items()))), ignore)
    p2 = write_npz(tmp_path / "b", header2, packed2)
    assert header2["mask_sha"] == header["mask_sha"]  # order of insertion does not matter
    assert p1.name == f"{header['mask_sha']}.npz" and p2.name == p1.name
    assert file_sha256(p1) == file_sha256(p2)  # the written file is byte-identical too

    pm = PackedMasks.open(p1)
    assert pm.mask_sha == header["mask_sha"]
    assert pm.header["knob"] == 3.25 and pm.header["noise_seed"] == 1 and pm.header["level"] == "L1"
    assert pm.header["clean_mask_sha"] == "0" * 64 and pm.header["ignore_index"] == ignore
    assert pm.tile_ids == sorted(tiles)
    for tid, m in tiles.items():
        back = pm.get(tid)
        assert back.dtype == m.dtype and back.shape == m.shape and np.array_equal(back, m)
    items = dict(pm)
    assert set(items) == set(tiles) and all(np.array_equal(items[t], tiles[t]) for t in tiles)
    assert pm.verify()
    pm.close()

    # packed size is as expected (bit-packing, before zip compression)
    n_px = sum(m.size for m in tiles.values())
    assert sum(v.size for v in packed.values()) == pytest.approx(n_px * bits / 8, abs=len(tiles))


def test_tampering_is_detected(binary_tiles, tmp_path):
    header, packed = _header_and_packed(binary_tiles, BURN_IGNORE)
    tid = header["tile_ids"][0]
    packed[tid] = packed[tid].copy()
    packed[tid][0] ^= 1
    assert payload_sha(header, packed) != header["mask_sha"]
    header_bad = dict(header)
    path = write_npz(tmp_path, header_bad, packed)
    assert not PackedMasks.open(path).verify()
    # a header change (knob) changes the sha as well
    header3, _ = pack_masks(binary_tiles, {**header, "knob": 3.5})
    assert header3["mask_sha"] != header["mask_sha"]


def test_clean_mask_sha_and_header_validation(binary_tiles):
    s1 = clean_mask_sha(binary_tiles, dataset="burn_scars", ignore_index=BURN_IGNORE)
    s2 = clean_mask_sha(dict(binary_tiles), dataset="burn_scars", ignore_index=BURN_IGNORE)
    assert s1 == s2 and len(s1) == 64
    changed = dict(binary_tiles)
    k = next(iter(changed))
    changed[k] = changed[k].copy()
    changed[k][0, 0] = 1 - changed[k][0, 0] if changed[k][0, 0] != BURN_IGNORE else 0
    assert clean_mask_sha(changed, dataset="burn_scars", ignore_index=BURN_IGNORE) != s1
    with pytest.raises(ValueError):
        build_header({HEADER_KEY: np.zeros((2, 2), np.uint8)}, dataset="x", noise_type="shift", level="L1", knob=1.0, noise_seed=1, clean_mask_sha=None, ignore_index=None)
    with pytest.raises(ValueError):
        build_header({}, dataset="x", noise_type="shift", level="L1", knob=1.0, noise_seed=1, clean_mask_sha=None, ignore_index=None)


def test_header_json_is_canonical(binary_tiles, tmp_path):
    header, packed = _header_and_packed(binary_tiles, BURN_IGNORE)
    path = write_npz(tmp_path, header, packed)
    raw = np.load(path)[HEADER_KEY]
    hdr = json.loads(bytes(raw).decode())
    assert hdr == header
    assert set(hdr) >= {"dataset", "type", "level", "knob", "noise_seed", "tile_ids", "clean_mask_sha", "mask_sha", "codes", "bits", "dtype", "shapes"}


def test_npz_bytes_are_reproducible_and_params_hash(binary_tiles, tmp_path):
    import zipfile

    header, packed = _header_and_packed(binary_tiles, BURN_IGNORE)
    path = write_npz(tmp_path, header, packed)
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        assert f"{HEADER_KEY}.npy" in names and all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in zf.infolist())
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in zf.infolist())
    # same payload, written into a fresh directory: byte-identical file
    again = write_npz(tmp_path / "again", header, packed)
    assert path.read_bytes() == again.read_bytes()
    # np.load reads it like any npz
    assert set(np.load(path).files) == {HEADER_KEY, *header["tile_ids"]}
    # generator parameters are part of the header, hence of the sha
    h2 = build_header(
        binary_tiles, dataset="synthetic", noise_type="shift", level="L1", knob=3.25, noise_seed=1,
        clean_mask_sha="0" * 64, ignore_index=BURN_IGNORE, params={"classes_per_tile": 2},
    )
    h2, _ = pack_masks(binary_tiles, h2)
    assert header["params"] == {} and h2["params"] == {"classes_per_tile": 2}
    assert h2["mask_sha"] != header["mask_sha"]
