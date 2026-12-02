"""Shared paths, configuration, and caching helpers for the facedyn tutorial notebooks.

Designed so the tutorial notebooks run cleanly inside ``examples/`` from a
standalone clone of the ``facedyn`` repository, reusing cached artefacts
whenever they match the current ``CONFIG`` fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Directory discovery
# ---------------------------------------------------------------------------
NOTEBOOKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = NOTEBOOKS_DIR.parent

# Ensure local helper modules (settings.py, bootstrap.py, run_cv.py) are importable
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

# Allow running against a local repository checkout when facedyn is not pip-installed
_LOCAL_FACEDYN_SRC = REPO_ROOT / "src"
if _LOCAL_FACEDYN_SRC.exists() and str(_LOCAL_FACEDYN_SRC) not in sys.path:
    sys.path.insert(0, str(_LOCAL_FACEDYN_SRC))

from settings import CONFIG  # noqa: E402

# Input and shared cache locations
DATA_FILE = NOTEBOOKS_DIR / "data" / "cuve2026_au_frames.csv.gz"
SHARED_RESULTS = NOTEBOOKS_DIR / "results"
SHARED_CACHE = NOTEBOOKS_DIR / "cache"

# Output locations written inside examples/outputs/ (gitignored)
OUT_DIR = NOTEBOOKS_DIR / "outputs"
RESULTS = OUT_DIR / "results"
FIGURES = OUT_DIR / "figures"
CACHE = OUT_DIR / "cache"
for _folder in (RESULTS, FIGURES, CACHE):
    _folder.mkdir(parents=True, exist_ok=True)


def config_hash(config: dict = CONFIG) -> str:
    """Return a 12-character SHA-256 fingerprint of the analysis configuration."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def _has_parquet_engine() -> bool:
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


_MANIFEST = CACHE / "manifest.json"


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Save a cached DataFrame tagged with the current CONFIG fingerprint.

    Uses Parquet when pyarrow or fastparquet is installed, falling back to
    compressed CSV so the notebooks run even in minimal Python environments.
    """
    manifest = json.loads(_MANIFEST.read_text()) if _MANIFEST.exists() else {}
    if _has_parquet_engine():
        path = CACHE / f"{name}.parquet"
        df.to_parquet(path)
        fmt = "parquet"
    else:
        path = CACHE / f"{name}.csv.gz"
        df.to_csv(path, index=False)
        fmt = "csv.gz"
    manifest[name] = {"hash": config_hash(), "format": fmt}
    _MANIFEST.write_text(json.dumps(manifest, indent=2))
    return path


def load_table(name: str) -> pd.DataFrame:
    """Load a cached DataFrame, verifying that its CONFIG fingerprint matches."""
    current = config_hash()
    manifest = json.loads(_MANIFEST.read_text()) if _MANIFEST.exists() else {}
    entry = manifest.get(name)
    if entry and entry.get("hash") == current:
        fmt = entry["format"]
        path = CACHE / f"{name}.{fmt}"
        if path.exists():
            return pd.read_parquet(path) if fmt == "parquet" else pd.read_csv(path)

    # Fallback to shared cache directory if present
    shared_manifest_path = SHARED_CACHE / "manifest.json"
    if _has_parquet_engine() and shared_manifest_path.exists():
        shared_manifest = json.loads(shared_manifest_path.read_text())
        shared_path = SHARED_CACHE / f"{name}.parquet"
        if shared_manifest.get(name) == current and shared_path.exists():
            return pd.read_parquet(shared_path)

    raise RuntimeError(
        f"Cached table '{name}' is missing or out of date for CONFIG hash {current}. "
        "Please run 01_data_preparation_and_splitting.ipynb first."
    )


def save_json(obj: dict, name: str) -> Path:
    """Write a JSON summary file into ``outputs/results/``."""
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def load_json(name: str) -> dict:
    """Read a JSON summary from ``outputs/results/``, falling back to ``results/``."""
    local = RESULTS / name
    if local.exists():
        return json.loads(local.read_text())
    shared = SHARED_RESULTS / name
    if shared.exists():
        return json.loads(shared.read_text())
    raise FileNotFoundError(f"Could not find {name} in {RESULTS} or {SHARED_RESULTS}")


def find_result_csv(name: str) -> Path | None:
    """Locate a result CSV in ``outputs/results/`` or fall back to ``results/``."""
    local = RESULTS / name
    if local.exists():
        return local
    shared = SHARED_RESULTS / name
    if shared.exists():
        return shared
    return None
