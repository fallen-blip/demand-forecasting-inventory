"""Small helpers for reading and writing data frames.

Parquet is used when pyarrow is installed. Without it the frames are stored as
pickle files, which keeps the offline sample run free of extra dependencies.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd

HAS_PARQUET = importlib.util.find_spec("pyarrow") is not None


def frame_path(directory: Path, name: str) -> Path:
    """Path for a stored frame, with the extension that matches the available engine."""
    return directory / (f"{name}.parquet" if HAS_PARQUET else f"{name}.pkl")


def write_frame(df: pd.DataFrame, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = frame_path(directory, name)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_pickle(path)
    return path


def read_frame(directory: Path, name: str) -> pd.DataFrame:
    """Read a frame written by :func:`write_frame`, whichever format it was saved in."""
    for suffix in (".parquet", ".pkl"):
        path = directory / f"{name}{suffix}"
        if path.exists():
            if suffix == ".parquet":
                return pd.read_parquet(path)
            return pd.read_pickle(path)
    raise FileNotFoundError(f"No stored frame '{name}' in {directory}. Run the earlier pipeline step first.")


def frame_exists(directory: Path, name: str) -> bool:
    return any((directory / f"{name}{s}").exists() for s in (".parquet", ".pkl"))


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
        fh.write("\n")


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(f"Not JSON serialisable: {type(value)}")
