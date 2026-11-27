"""Fixed tile-id lists: FLAIR-2 1000/250, the 25% train subset (A4) and the 64 memorisation crops (C22).

Lists are generated **once on the master** from a seed-0 shuffle of the sorted tile ids and shipped
(their sha256 enters ``run_id``); every host only loads them. Formats:

* ``flair2_subset_1000_250.json``: ``{"dataset", "seed", "source_split", "train": [...], "val": [...]}``
* ``<dataset>_clean25.txt``: one tile id per line (``#`` comments allowed)
* ``<dataset>_memcrops64.json``: ``{"dataset", "seed", "crop_size", "crops": [{"tile_id", "y", "x"}, ...]}``

CLI (needs the dataset on disk, except for ``toy``)::

    python -m geocv.data.subsets flair2   --out configs/datasets/flair2_subset_1000_250.json
    python -m geocv.data.subsets clean25  --dataset burn_scars --out configs/datasets/subsets/burn_scars_clean25.txt
    python -m geocv.data.subsets memcrops --dataset burn_scars --out configs/datasets/subsets/burn_scars_memcrops64.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

SEED = 0
FLAIR2_TRAIN, FLAIR2_VAL = 1000, 250
CLEAN25_FRACTION = 0.25
N_MEMCROPS = 64


@dataclass(frozen=True)
class MemCrop:
    tile_id: str
    y: int
    x: int


# ----------------------------------------------------------------------------- loaders


def read_id_list(path: str | os.PathLike) -> list[str]:
    """Tile ids from a text list (one per line, blank lines and ``#`` comments skipped)."""
    ids: list[str] = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                ids.append(s)
    if not ids:
        raise ValueError(f"{path} holds no tile ids")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has duplicate tile ids")
    return ids


def read_train_val_split(path: str | os.PathLike) -> tuple[list[str], list[str]]:
    """(train ids, val ids) of a fixed train/val subset file (FLAIR-2 1000/250)."""
    with open(path) as f:
        d = json.load(f)
    for k in ("train", "val"):
        if not isinstance(d.get(k), list) or not d[k]:
            raise ValueError(f"{path}: missing or empty {k!r} list")
    train, val = [str(t) for t in d["train"]], [str(t) for t in d["val"]]
    if set(train) & set(val):
        raise ValueError(f"{path}: train and val lists overlap")
    return train, val


def read_memcrops(path: str | os.PathLike) -> list[MemCrop]:
    with open(path) as f:
        d = json.load(f)
    crops = d.get("crops")
    if not isinstance(crops, list) or not crops:
        raise ValueError(f"{path}: missing or empty 'crops'")
    return [MemCrop(str(c["tile_id"]), int(c["y"]), int(c["x"])) for c in crops]


# ----------------------------------------------------------------------------- generators


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def flair2_train_val(train_ids: Sequence[str], *, seed: int = SEED, n_train: int = FLAIR2_TRAIN,
                     n_val: int = FLAIR2_VAL, dataset: str = "flair2") -> dict:
    """Seed-0 shuffle of the sorted GB-2 train ids: first ``n_train`` train, next ``n_val`` val."""
    ids = sorted(set(map(str, train_ids)))
    if len(ids) < n_train + n_val:
        raise ValueError(f"need at least {n_train + n_val} train tiles, got {len(ids)}")
    perm = _rng(seed).permutation(len(ids))
    picked = [ids[i] for i in perm[: n_train + n_val]]
    return {"dataset": dataset, "seed": seed, "source_split": "train", "n_source": len(ids),
            "train": picked[:n_train], "val": picked[n_train:]}


def clean25(dataset: str, train_ids: Sequence[str], *, seed: int = SEED, fraction: float = CLEAN25_FRACTION) -> list[str]:
    """Seed-0 shuffle of the (effective) sorted train ids, first round(fraction * n)."""
    ids = sorted(set(map(str, train_ids)))
    n = max(1, int(round(fraction * len(ids))))
    perm = _rng(seed).permutation(len(ids))
    return [ids[i] for i in perm[:n]]


def memcrops(dataset: str, train_ids: Sequence[str], *, tile_size: int, crop_size: int, seed: int = SEED,
             n: int = N_MEMCROPS) -> dict:
    """``n`` fixed (tile_id, y, x) crops drawn from the sorted train ids with a seed-0 generator."""
    ids = sorted(set(map(str, train_ids)))
    if crop_size > tile_size:
        raise ValueError("crop_size must not exceed tile_size")
    rng = _rng(seed)
    tiles = rng.choice(np.array(ids, dtype=object), size=n, replace=len(ids) < n)
    lim = tile_size - crop_size + 1
    ys, xs = rng.integers(0, lim, size=n), rng.integers(0, lim, size=n)
    return {"dataset": dataset, "seed": seed, "tile_size": tile_size, "crop_size": crop_size,
            "crops": [{"tile_id": str(t), "y": int(y), "x": int(x)} for t, y, x in zip(tiles, ys, xs)]}


def write_id_list(path: str | os.PathLike, ids: Sequence[str], header: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {header}\n" + "".join(f"{t}\n" for t in ids))


def write_json(path: str | os.PathLike, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1) + "\n")


# ----------------------------------------------------------------------------- CLI


def _dataset_yaml(dataset: str, repo_root: Path) -> dict:
    from geocv.config import load_yaml

    return load_yaml(repo_root / "configs" / "datasets" / f"{dataset}.yaml")


def _train_ids(dataset: str, repo_root: Path) -> tuple[list[str], dict]:
    """Effective train ids of a dataset (FLAIR-2: the fixed 1000 list) and its YAML."""
    from geocv.data.tiles import list_tile_ids

    ds_y = _dataset_yaml(dataset, repo_root)
    tv = (ds_y.get("subsets") or {}).get("train_val")
    if tv:
        path = Path(tv) if Path(tv).is_absolute() else repo_root / tv
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: generate the FLAIR-2 1000/250 list first (`subsets flair2`)")
        ids, _ = read_train_val_split(path)
        return ids, ds_y
    return list_tile_ids(ds_y, "train"), ds_y


def main(argv: list[str] | None = None) -> int:
    from geocv.config import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("flair2", help="fixed 1000/250 train/val ids from the GB-2 FLAIR-2 train split")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=SEED)
    # Extension datasets with a GB-2 train split larger than 1,000 tiles (cloudsen12, spacenet2, kuro_siwo):
    # the FLAIR-2 rule (seed-0 shuffle of the sorted GB-2 train ids, first 1000 train / next 250 val) by dataset name.
    t = sub.add_parser("trainval", help="fixed n_train/n_val train/val ids from a dataset's GB-2 train split (FLAIR-2 rule)")
    t.add_argument("--dataset", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--n-train", type=int, default=FLAIR2_TRAIN)
    t.add_argument("--n-val", type=int, default=FLAIR2_VAL)
    # the train/val tiles of the fixed list that a real pair covers (Kuro Siwo: CEMS rasters for 480 of 1,250)
    r = sub.add_parser("realcov", help="train/val ids covered by the real pair: those with a weak raster <weak-dir>/<id>.npy "
                                       "or (--mask) those in the packed REAL mask file")
    r.add_argument("--dataset", required=True)
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--weak-dir")
    src.add_argument("--mask", help="packed REAL mask (.npz); its tile ids are the covered tiles (DFC2020)")
    r.add_argument("--out", required=True)
    for name in ("clean25", "memcrops"):
        q = sub.add_parser(name)
        q.add_argument("--dataset", required=True)
        q.add_argument("--out", required=True)
        q.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--hashes", default=None,
                    help="hashes.txt to append '<sha256>  <path relative to it>' to (default <repo-root>/configs/hashes.txt; "
                         "'none' to skip). grid.py bind-masks reads this file, so no line is ever typed by hand.")
    a = ap.parse_args(argv)
    root = Path(a.repo_root)
    hashes = None if (a.hashes or "").lower() == "none" else Path(a.hashes) if a.hashes else root / "configs" / "hashes.txt"
    if a.cmd == "flair2":
        from geocv.data.tiles import list_tile_ids

        ids = list_tile_ids(_dataset_yaml("flair2", root), "train")
        write_json(a.out, flair2_train_val(ids, seed=a.seed))
        print(f"wrote {a.out}: {FLAIR2_TRAIN} train / {FLAIR2_VAL} val of {len(ids)} GB-2 train tiles")
        _record(hashes, Path(a.out))
        return 0
    if a.cmd == "trainval":
        from geocv.data.tiles import list_tile_ids

        ids = list_tile_ids(_dataset_yaml(a.dataset, root), "train")
        write_json(a.out, flair2_train_val(ids, seed=a.seed, n_train=a.n_train, n_val=a.n_val, dataset=a.dataset))
        print(f"wrote {a.out}: {a.n_train} train / {a.n_val} val of {len(ids)} GB-2 train tiles of {a.dataset}")
        _record(hashes, Path(a.out))
        return 0
    if a.cmd == "realcov":
        ds_y = _dataset_yaml(a.dataset, root)
        tv = (ds_y.get("subsets") or {}).get("train_val")
        if tv:
            tr, va = read_train_val_split(root / tv)
            base = str(tv)
        else:   # whole splits (DFC2020): train and validation tile ids of the dataset itself
            from geocv.data.tiles import list_tile_ids

            tr, va = list_tile_ids(ds_y, "train"), list_tile_ids(ds_y, "validation")
            base = "the dataset's train and validation splits"
        if a.mask:
            from geocv.noise.pack import PackedMasks

            have = set(PackedMasks.open(Path(a.mask).expanduser()).tile_ids)
            how = "tiles of the packed REAL mask (the real pair's weak label carries a class there)"
        else:
            have = {p.stem for p in Path(a.weak_dir).expanduser().glob("*.npy")}
            how = "a weak raster in the real-pair weak dir"
        obj = {"dataset": a.dataset, "rule": f"ids of {base} with {how}",
               "train": [t for t in tr if t in have], "val": [t for t in va if t in have]}
        if not obj["train"] or not obj["val"]:
            raise SystemExit(f"realcov: empty train ({len(obj['train'])}) or val ({len(obj['val'])}) list")
        write_json(a.out, obj)
        print(f"wrote {a.out}: {len(obj['train'])} of {len(tr)} train / {len(obj['val'])} of {len(va)} val ids covered")
        _record(hashes, Path(a.out))
        return 0
    ids, ds_y = _train_ids(a.dataset, root)
    if a.cmd == "clean25":
        picked = clean25(a.dataset, ids, seed=a.seed)
        write_id_list(a.out, picked, f"{a.dataset} 25% train subset (A4): {len(picked)} of {len(ids)} tiles, seed {a.seed}")
        print(f"wrote {a.out}: {len(picked)} ids")
    else:
        obj = memcrops(a.dataset, ids, tile_size=int(ds_y.get("tile_size", 512)),
                       crop_size=int(ds_y.get("crop_size", 224)), seed=a.seed)
        write_json(a.out, obj)
        print(f"wrote {a.out}: {N_MEMCROPS} crops")
    _record(hashes, Path(a.out))
    return 0


def _record(hashes: Path | None, out: Path) -> None:
    if hashes is None:
        return
    from geocv.artefacts import hashes_line, record_artefact

    sha = record_artefact(hashes, out)
    print(f"hashes: {hashes_line(hashes, sha, out)}  -> {hashes}")


if __name__ == "__main__":
    raise SystemExit(main())
