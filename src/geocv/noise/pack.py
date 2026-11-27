"""Bit-packed mask containers: ``<mask_sha>.npz`` per (dataset, type, level, realisation).

Layout of the npz: one uint8 member per tile keyed by ``tile_id`` (the pixel
values mapped to indices into ``header["codes"]`` and packed at 1/2/4/8 bits
per pixel), plus a ``__header__`` member holding the JSON header. The header
carries dataset, type, level, knob, noise_seed, tile_ids, clean_mask_sha,
codes, bits, dtype and per-tile shapes.

``mask_sha`` is the sha256 of the canonical payload (header without the
``mask_sha`` field, then every packed tile in ``tile_ids`` order), so it does
not depend on zip/zlib details and can be re-verified after unpacking. The
sha256 of the file itself is reported separately for ``configs/hashes.txt``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import numpy as np

HEADER_KEY = "__header__"
_FORMAT = "geocv-masks-v1"


def bits_for(n_codes: int) -> int:
    if n_codes <= 0:
        raise ValueError("need at least one code")
    for b in (1, 2, 4, 8):
        if n_codes <= 1 << b:
            return b
    raise NotImplementedError(f"{n_codes} distinct label values do not fit in 8 bits")


def pack_array(arr: np.ndarray, codes: np.ndarray, bits: int) -> np.ndarray:
    """Map ``arr`` onto indices into the sorted ``codes`` and pack ``bits`` per pixel."""
    idx = np.searchsorted(codes, arr.ravel())
    if idx.max(initial=0) >= codes.size or not np.array_equal(codes[np.minimum(idx, codes.size - 1)], arr.ravel()):
        raise ValueError("array contains values outside the code table")
    idx = idx.astype(np.uint8)
    if bits == 8:
        return idx
    per = 8 // bits
    pad = (-idx.size) % per
    if pad:
        idx = np.concatenate([idx, np.zeros(pad, np.uint8)])
    idx = idx.reshape(-1, per)
    out = np.zeros(idx.shape[0], np.uint8)
    for j in range(per):
        out |= idx[:, j] << np.uint8(bits * j)
    return out


def unpack_array(packed: np.ndarray, shape: tuple[int, ...], dtype: np.dtype, codes: np.ndarray, bits: int) -> np.ndarray:
    n = int(np.prod(shape))
    if bits == 8:
        idx = packed[:n]
    else:
        per = 8 // bits
        mask = np.uint8((1 << bits) - 1)
        cols = [(packed >> np.uint8(bits * j)) & mask for j in range(per)]
        idx = np.stack(cols, axis=1).ravel()[:n]
    return codes.astype(dtype, copy=False)[idx].reshape(shape)


def _canonical_json(obj: Mapping) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def payload_sha(header: Mapping, packed: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    hdr = {k: v for k, v in header.items() if k != "mask_sha"}
    h.update(_canonical_json(hdr))
    for tid in header["tile_ids"]:
        h.update(tid.encode("utf-8"))
        h.update(np.ascontiguousarray(packed[tid]).tobytes())
    return h.hexdigest()


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _code_table(masks: Iterable[np.ndarray], ignore_index: int | None) -> np.ndarray:
    vals: set[int] = set() if ignore_index is None else {int(ignore_index)}
    for m in masks:
        vals.update(int(v) for v in np.unique(m))
    return np.array(sorted(vals), dtype=np.int64)


def build_header(
    masks: Mapping[str, np.ndarray],
    *,
    dataset: str,
    noise_type: str,
    level: str,
    knob: float | None,
    noise_seed: int | None,
    clean_mask_sha: str | None,
    ignore_index: int | None,
    codes: np.ndarray | None = None,
    params: Mapping[str, object] | None = None,
) -> dict:
    if not masks:
        raise ValueError("no masks to pack")
    if HEADER_KEY in masks:
        raise ValueError(f"tile_id {HEADER_KEY!r} is reserved")
    tile_ids = sorted(masks)
    dtypes = {str(masks[t].dtype) for t in tile_ids}
    if len(dtypes) != 1:
        raise ValueError(f"all masks must share one dtype, got {sorted(dtypes)}")
    if codes is None:
        codes = _code_table((masks[t] for t in tile_ids), ignore_index)
    return {
        "format": _FORMAT,
        "dataset": dataset,
        "type": noise_type,
        "level": level,
        "knob": knob,
        "params": dict(params or {}),
        "noise_seed": noise_seed,
        "ignore_index": ignore_index,
        "clean_mask_sha": clean_mask_sha,
        "dtype": dtypes.pop(),
        "codes": [int(c) for c in codes],
        "bits": bits_for(int(codes.size)),
        "tile_ids": tile_ids,
        "shapes": {t: list(masks[t].shape) for t in tile_ids},
    }


def pack_masks(masks: Mapping[str, np.ndarray], header: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Pack every tile; returns the header (with ``mask_sha`` filled in) and packed tiles."""
    codes = np.array(header["codes"], dtype=np.int64)
    bits = int(header["bits"])
    packed = {t: pack_array(masks[t], codes, bits) for t in header["tile_ids"]}
    header = dict(header)
    header["mask_sha"] = payload_sha(header, packed)
    return header, packed


_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


def write_npz(out_dir: str | os.PathLike, header: dict, packed: Mapping[str, np.ndarray]) -> Path:
    """Write ``<out_dir>/<mask_sha>.npz`` (deflate-compressed, ``np.load``-compatible); returns the path.

    The zip is written member by member with a fixed timestamp so the file
    bytes (and the file sha256 in ``configs/hashes.txt``) are reproducible;
    ``np.savez_compressed`` stamps entries with the wall clock.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{header['mask_sha']}.npz"
    members = {HEADER_KEY: np.frombuffer(_canonical_json(header), dtype=np.uint8)}
    members.update({t: np.ascontiguousarray(packed[t]) for t in header["tile_ids"]})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, arr in members.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with zf.open(info, "w", force_zip64=True) as fid:
                np.lib.format.write_array(fid, arr, allow_pickle=False)
    tmp = path.with_suffix(".npz.tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)
    return path


@dataclass
class PackedMasks:
    """Lazy reader for one packed-mask file."""

    header: dict
    _npz: np.lib.npyio.NpzFile

    @classmethod
    def open(cls, path: str | os.PathLike) -> "PackedMasks":
        npz = np.load(path, allow_pickle=False)
        if HEADER_KEY not in npz.files:
            raise ValueError(f"{path} is not a geocv mask file (no {HEADER_KEY})")
        header = json.loads(bytes(npz[HEADER_KEY]).decode("utf-8"))
        if header.get("format") != _FORMAT:
            raise ValueError(f"unsupported mask file format {header.get('format')!r}")
        return cls(header, npz)

    @property
    def tile_ids(self) -> list[str]:
        return list(self.header["tile_ids"])

    @property
    def mask_sha(self) -> str:
        return self.header["mask_sha"]

    def packed(self, tile_id: str) -> np.ndarray:
        return self._npz[tile_id]

    def get(self, tile_id: str) -> np.ndarray:
        h = self.header
        return unpack_array(
            self._npz[tile_id],
            tuple(h["shapes"][tile_id]),
            np.dtype(h["dtype"]),
            np.array(h["codes"], dtype=np.int64),
            int(h["bits"]),
        )

    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]:
        for t in self.tile_ids:
            yield t, self.get(t)

    def verify(self) -> bool:
        """Recompute the payload sha and compare it with the header."""
        packed = {t: self._npz[t] for t in self.tile_ids}
        return payload_sha(self.header, packed) == self.mask_sha

    def close(self) -> None:
        self._npz.close()


def clean_mask_sha(masks: Mapping[str, np.ndarray], *, dataset: str, ignore_index: int | None) -> str:
    """Payload sha of the clean masks, packed with the same scheme (recorded in every noisy header)."""
    header = build_header(
        masks,
        dataset=dataset,
        noise_type="clean",
        level="clean",
        knob=None,
        noise_seed=None,
        clean_mask_sha=None,
        ignore_index=ignore_index,
    )
    header, _ = pack_masks(masks, header)
    return header["mask_sha"]
