"""Spatially structured label-noise generators, calibration and mask packing (CPU, numpy/scipy)."""

from geocv.noise.generators import (GENERATORS, KNOB_BOUNDS, VARIANT_GENERATORS, boundary, boundary_dilate, coarse,
                                    corrupt, omission, shift, shift_fixed)
from geocv.noise.metrics import AgreementStats, default_boundary_d
from geocv.noise.pack import PackedMasks, build_header, clean_mask_sha, pack_masks, write_npz
from geocv.noise.rng import ALL_TYPES, NOISE_TYPES, VARIANT_TYPES, realise_knob, tile_rng

__all__ = [
    "ALL_TYPES",
    "GENERATORS",
    "KNOB_BOUNDS",
    "NOISE_TYPES",
    "AgreementStats",
    "PackedMasks",
    "VARIANT_GENERATORS",
    "VARIANT_TYPES",
    "boundary",
    "boundary_dilate",
    "build_header",
    "clean_mask_sha",
    "coarse",
    "corrupt",
    "default_boundary_d",
    "omission",
    "pack_masks",
    "realise_knob",
    "shift",
    "shift_fixed",
    "tile_rng",
    "write_npz",
]
