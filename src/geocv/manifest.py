"""Write ``configs/manifest.json``: sha256 of every artefact a worker must hold before its first job.

    python -m geocv.manifest --out configs/manifest.json [--data ~/data/geocv] [--hub ~/hf/hub] [--no-weights]

Entries are ``{"<path>": {"sha256": ..., "bytes": ...}}`` with paths relative to the roots the
worker-side verifier searches: ``$GEOCV_DATA`` for the
tortilla files and ``masks/<sha>.npz``, ``$HF_HOME/hub`` for weights, ``$HOME`` for the repo's
subset lists (``repo/configs/...``). The server serves the file at
``/api/v1/artifacts/manifest.json``. Run it on the master after the datasets, masks, weights and
subset lists exist; re-run whenever one of them changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from geocv.artefacts import file_sha256
from geocv.config import REPO_ROOT, load_yaml

DATASET_FILES = {"burn_scars": "geobench_burn_scars.tortilla", "flair2": "geobench_flair2.tortilla"}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".json", ".txt", ".yaml", ".model")


def _entry(path: Path) -> dict[str, Any]:
    return {"sha256": file_sha256(path), "bytes": path.stat().st_size}


def dataset_entries(data_root: Path, datasets: dict[str, str] = DATASET_FILES) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ds, fname in datasets.items():
        p = data_root / ds / fname
        if p.is_file():
            out[f"{ds}/{fname}"] = _entry(p)
    # Sen1Floods11 (stretch) is a directory tree; record whatever regular files exist under it.
    s1 = data_root / "sen1floods11"
    if s1.is_dir():
        for p in sorted(x for x in s1.rglob("*") if x.is_file()):
            out[p.relative_to(data_root).as_posix()] = _entry(p)
    return out


def mask_entries(masks_dir: Path) -> dict[str, dict[str, Any]]:
    """``masks/<file sha>.npz`` for every real file (symlinked grid names are aliases of the same file)."""
    out: dict[str, dict[str, Any]] = {}
    if not masks_dir.is_dir():
        return out
    seen: set[Path] = set()
    for p in sorted(masks_dir.glob("*.npz")):
        real = p.resolve()
        if real in seen:
            continue
        seen.add(real)
        sha = file_sha256(real)
        out[f"masks/{sha}.npz"] = {"sha256": sha, "bytes": real.stat().st_size}
    return out


def subset_entries(repo_root: Path, home: Path) -> dict[str, dict[str, Any]]:
    """Every subset list named by configs/datasets/*.yaml (train_val, clean25, memcrops), relative to $HOME."""
    out: dict[str, dict[str, Any]] = {}
    ds_dir = repo_root / "configs" / "datasets"
    for y in sorted(ds_dir.glob("*.yaml")):
        subs = load_yaml(y).get("subsets") or {}
        for key in ("train_val", "clean25", "memcrops"):
            rel = subs.get(key)
            if not rel:
                continue
            p = Path(str(rel)) if Path(str(rel)).is_absolute() else repo_root / str(rel)
            if not p.is_file():
                continue
            try:
                name = p.resolve().relative_to(home.resolve()).as_posix()
            except ValueError:
                name = str(p.resolve())
            out[name] = _entry(p)
    return out


def weight_entries(hub: Path) -> dict[str, dict[str, Any]]:
    """Files under ``<hub>/models--*/snapshots/*/`` (the resolved HF cache), relative to the hub dir."""
    out: dict[str, dict[str, Any]] = {}
    if not hub.is_dir():
        return out
    for snap_root in sorted(hub.glob("models--*/snapshots/*")):
        for p in sorted(x for x in snap_root.rglob("*") if x.is_file() or x.is_symlink()):
            if p.suffix not in WEIGHT_SUFFIXES:
                continue
            real = p.resolve()
            if not real.is_file():
                continue
            out[p.relative_to(hub).as_posix()] = {"sha256": file_sha256(real), "bytes": real.stat().st_size}
    return out


def build_manifest(*, data_root: Path, masks_dir: Path, hub: Path | None, repo_root: Path, home: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    files.update(dataset_entries(data_root))
    files.update(mask_entries(masks_dir))
    files.update(subset_entries(repo_root, home))
    if hub is not None:
        files.update(weight_entries(hub))
    return {
        "version": 1,
        "generated": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "roots": {"data": str(data_root), "masks": str(masks_dir), "hub": str(hub) if hub else None, "home": str(home)},
        "files": files,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO_ROOT / "configs" / "manifest.json"))
    ap.add_argument("--data", default=os.environ.get("GEOCV_DATA", str(Path.home() / "data" / "geocv")))
    ap.add_argument("--masks", default=None, help="masks dir (default <data>/masks, falling back to configs/masks)")
    ap.add_argument("--hub", default=str(Path(os.environ.get("HF_HOME", str(Path.home() / "hf"))) / "hub"))
    ap.add_argument("--no-weights", action="store_true", help="skip the HF hub (fast; weights are then unverified)")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--home", default=str(Path.home()))
    ap.add_argument("--require", type=int, default=1, help="exit 1 when fewer than this many files were recorded")
    a = ap.parse_args(argv)
    data_root = Path(a.data).expanduser()
    repo_root = Path(a.repo_root)
    masks_dir = Path(a.masks).expanduser() if a.masks else (
        data_root / "masks" if (data_root / "masks").is_dir() else repo_root / "configs" / "masks")
    doc = build_manifest(data_root=data_root, masks_dir=masks_dir, hub=None if a.no_weights else Path(a.hub).expanduser(),
                         repo_root=repo_root, home=Path(a.home).expanduser())
    n = len(doc["files"])
    if n < a.require:
        print(f"manifest: only {n} file(s) found under data={data_root} masks={masks_dir}; nothing written", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    kinds = {
        "datasets": sum(1 for k in doc["files"] if k.split("/")[0] in DATASET_FILES or k.startswith("sen1floods11/")),
        "masks": sum(1 for k in doc["files"] if k.startswith("masks/")),
        "weights": sum(1 for k in doc["files"] if k.startswith("models--")),
    }
    kinds["subsets"] = n - sum(kinds.values())
    print(f"wrote {out}: {n} files ({', '.join(f'{k} {v}' for k, v in kinds.items())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
