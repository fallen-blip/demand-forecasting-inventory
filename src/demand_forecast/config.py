"""Loading the YAML config and resolving the paths for a real or a sample run."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("configs/default.yaml")


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with ``updates`` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class RunContext:
    """Everything a pipeline step needs: the resolved config and where to read and write."""

    cfg: dict[str, Any]
    sample: bool
    raw_dir: Path
    processed_dir: Path
    results_dir: Path

    def ensure_dirs(self) -> None:
        for path in (self.raw_dir, self.processed_dir, self.results_dir):
            path.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read a YAML config file into a plain dict."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def make_context(cfg: dict[str, Any], sample: bool = False, base_dir: str | Path = ".") -> RunContext:
    """Build a run context.

    A sample run applies the ``sample.overrides`` block and writes to the sample
    folders, so it can never overwrite the real processed data or results.
    """
    base = Path(base_dir)
    if sample:
        cfg = deep_update(cfg, cfg.get("sample", {}).get("overrides", {}))
        processed = base / cfg["sample"]["processed_dir"]
        return RunContext(
            cfg=cfg,
            sample=True,
            raw_dir=processed / "raw",
            processed_dir=processed,
            results_dir=base / cfg["sample"]["results_dir"],
        )
    return RunContext(
        cfg=cfg,
        sample=False,
        raw_dir=base / cfg["paths"]["raw_dir"],
        processed_dir=base / cfg["paths"]["processed_dir"],
        results_dir=base / cfg["paths"]["results_dir"],
    )
