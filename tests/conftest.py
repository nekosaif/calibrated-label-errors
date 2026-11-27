"""Repo-wide pytest setup: make the package importable without installing.

`pip install -e .` (root pyproject.toml) makes this redundant; the per-suite conftests keep
their own inserts so each suite also runs on its own.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for rel in ("src", "."):
    p = str(REPO / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
