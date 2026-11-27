"""Artefact hash registry: ``configs/hashes.txt`` in ``sha256sum`` format, written by the mask
generator (``geocv.noise.calibrate``) and the subset-list generator (``geocv.data.subsets``) and
read by ``grid.py bind-masks``. Paths are relative to the directory of hashes.txt (``configs/``),
which is exactly how ``configs/grid.yaml`` ``artefacts`` names them."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from pathlib import Path


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes_line(hashes_path: Path, sha: str, path: Path) -> str:
    absolute = Path(os.path.abspath(path))  # keep a symlink's own name, do not follow it
    try:
        rel = absolute.relative_to(hashes_path.resolve().parent)
    except ValueError:
        rel = absolute
    return f"{sha}  {rel.as_posix()}"


def append_hashes(hashes_path: Path, entries: Iterable[tuple[str, Path]]) -> list[str]:
    """Append ``<sha256>  <relative path>`` lines that are not present yet; returns the lines added.

    A path that is already listed with a *different* sha is an error: the artefact changed and the
    operator must decide (grid.py bind-masks would otherwise bind a stale sha silently).
    """
    hashes_path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines = hashes_path.read_text().splitlines() if hashes_path.exists() else []
    existing = set(existing_lines)
    by_path: dict[str, str] = {}
    for line in existing_lines:
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#"):
            by_path[parts[1]] = parts[0]
    added: list[str] = []
    with hashes_path.open("a") as f:
        for sha, path in entries:
            line = hashes_line(hashes_path, sha, path)
            rel = line.split("  ", 1)[1]
            if rel in by_path and by_path[rel] != sha:
                raise ValueError(
                    f"{hashes_path}: {rel} is already listed with sha {by_path[rel]}, new file hashes to {sha}; "
                    "remove the stale line (and re-run grid.py bind-masks) if the artefact was regenerated on purpose"
                )
            if line not in existing:
                f.write(line + "\n")
                existing.add(line)
                by_path[rel] = sha
                added.append(line)
    return added


def record_artefact(hashes_path: Path, path: Path) -> str:
    """Hash one generated artefact and append it to hashes.txt; returns the sha256."""
    sha = file_sha256(path)
    append_hashes(hashes_path, [(sha, Path(path))])
    return sha
