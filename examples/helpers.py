"""Folders and small helpers shared by every notebook.

- Where things live (data, results, figures, cache).
- Saving results, so every number in the paper comes from a file.
- The settings "fingerprint", and a check that cached data was made with
  the current settings.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from settings import CONFIG

# --- Folders. The notebooks live in "Paper 3 (Emotion)/analysis". ---
ANALYSIS = Path(__file__).resolve().parent
DATA_FILE = ANALYSIS / "data" / "cuve2026_au_frames.csv.gz"  # made by make_shared_data.py
RESULTS = ANALYSIS / "results"  # numbers (JSON and CSV)
FIGURES = ANALYSIS / "figures"  # plots
CACHE = ANALYSIS / "cache"  # cleaned data, reused by later notebooks
for folder in (RESULTS, FIGURES, CACHE):
    folder.mkdir(exist_ok=True)


def config_hash(config=CONFIG):
    """A short code that changes whenever any setting changes."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def save_json(obj, name):
    """Save a result to results/<name>."""
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(name):
    """Read a result saved with save_json."""
    return json.loads((RESULTS / name).read_text())


# --- Cache. Each cached table is stored with the fingerprint of the settings
#     that made it, so out-of-date data can never be used by mistake. ---
_MANIFEST = CACHE / "manifest.json"


def save_cache(df, name):
    """Save a table to cache/<name>.parquet, noting the current settings."""
    df.to_parquet(CACHE / f"{name}.parquet")
    manifest = json.loads(_MANIFEST.read_text()) if _MANIFEST.exists() else {}
    manifest[name] = config_hash()
    _MANIFEST.write_text(json.dumps(manifest, indent=2))


def load_cache(name):
    """Load cache/<name>.parquet, stopping if it was made with other settings."""
    manifest = json.loads(_MANIFEST.read_text()) if _MANIFEST.exists() else {}
    if manifest.get(name) != config_hash():
        raise RuntimeError(
            f"cache/{name}.parquet is missing or was made with different settings. "
            "Re-run 00_prepare_data.ipynb first."
        )
    return pd.read_parquet(CACHE / f"{name}.parquet")
