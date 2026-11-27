"""Make ``cle.metrics`` and ``analysis`` importable without installing the package.

``cle.metrics`` is loaded by file path if ``import cle`` fails (another component's
``cle/__init__.py`` may import heavy dependencies that are absent in a bare test venv).
"""
import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    importlib.import_module("cle.metrics")
except Exception:
    spec = importlib.util.spec_from_file_location("cle.metrics", ROOT / "src" / "cle" / "metrics.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cle.metrics"] = mod
    spec.loader.exec_module(mod)
