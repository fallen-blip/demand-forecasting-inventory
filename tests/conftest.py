from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand_forecast.config import deep_update, load_config
from demand_forecast.panel import Panel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def small_cfg(cfg: dict) -> dict:
    """Config for fast tests: a small sample, few origins, a light LightGBM."""
    return deep_update(
        cfg,
        {
            "sample": {"n_skus": 30, "seed": 3, "overrides": {
                "panel": {"top_n": 20, "min_history_weeks": 20, "min_nonzero_weeks": 4},
                "backtest": {"n_origins": 14, "n_selection_origins": 6, "n_jobs": 1},
                "models": {"lightgbm": {"num_boost_round": 30, "params": {"num_threads": 1}}},
                "simulation": {"service_levels": [0.9, 0.95]},
            }},
        },
    )


def make_panel(units: np.ndarray, start: str = "2010-01-04", price: np.ndarray | None = None) -> Panel:
    units = np.asarray(units, dtype=float)
    if units.ndim == 1:
        units = units[None, :]
    weeks = pd.date_range(start, periods=units.shape[1], freq="7D")
    if price is None:
        price = np.where(np.nan_to_num(units) > 0, 2.0, np.nan)
    skus = np.array([f"SKU{i}" for i in range(units.shape[0])], dtype=object)
    return Panel(skus, weeks, units, np.asarray(price, dtype=float))


@pytest.fixture
def random_panel() -> Panel:
    """Twelve SKUs over 90 weeks: a mix of steady and intermittent series, two launched late."""
    rng = np.random.default_rng(0)
    n, t = 12, 90
    units = np.zeros((n, t))
    for i in range(n):
        if i % 2 == 0:
            units[i] = rng.poisson(20 + 3 * i, t)
        else:
            units[i] = rng.poisson(6, t) * (rng.random(t) < 0.35)
    units[3, :15] = np.nan
    units[8, :30] = np.nan
    price = np.where(np.nan_to_num(units) > 0, rng.uniform(1, 5, (n, 1)) * rng.uniform(0.9, 1.1, (n, t)), np.nan)
    return make_panel(units, price=price)
